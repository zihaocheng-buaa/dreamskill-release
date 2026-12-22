"""VitaBench reference paths can use only IDs already exposed on the same path."""

import pytest

from benchmark.l3_synthesis import stage3_env
from benchmark.l3_synthesis.blueprint.b1_b2 import discover_l3_personas
from benchmark.l3_synthesis.blueprint.b4_replay import replay_trajectory
from benchmark.l3_synthesis.blueprint.env import load_clean_base_states
from eval.dataset import PublicSession


@pytest.fixture(scope="module")
def vita():
    seed = discover_l3_personas(backend="vitabench")["vb_U001037"]
    units = ["ota", "instore", "delivery"]
    states = load_clean_base_states("vitabench", units, persona_seed=seed)
    store = next(iter(states["delivery"]["stores"].values()))
    store["products"].append(dict(store["products"][0], name="Extra noodles", product_id="N-2"))
    names = [
        "train_ticket_search", "get_ota_train_info", "create_train_order",
        "flight_search_recommend", "get_ota_flight_info",
        "hotel_search_recommend", "get_ota_hotel_info", "create_hotel_order",
        "attractions_search_recommend", "get_ota_attraction_info", "create_attraction_order",
        "instore_shop_search_recommend", "instore_product_search_recommend", "instore_book",
        "create_instore_product_order", "delivery_store_search_recommend", "get_delivery_store_info",
        "get_delivery_product_info", "create_delivery_order",
    ]
    env, tools = stage3_env.build_tool_env(
        "vitabench", dict(units=units, allowed_tool_names=names), {},
        base_states=states, persona_seed=seed, scenario_clock="2025-01-01 08:00:00",
    )

    def replay(*calls, prompt="Book it."):
        public = PublicSession(session_id="L01", phase="learning", initial_prompt=prompt, tools=tools)
        session, *_ = replay_trajectory(public, env, list(calls), label="L01", max_turn=2)
        return session

    return states, replay


def call(name, turn=1, **arguments):
    return dict(turn=turn, name=name, arguments=arguments)


@pytest.mark.parametrize("kind", ["train", "hotel", "flight", "attraction"])
def test_ota_detail_needs_the_actual_result_or_exact_public_id(vita, kind):
    states, replay = vita
    key = f"{kind}_id"
    target = next(iter(states["ota"][kind + "s"]))
    detail = call(f"get_ota_{kind}_info", **{key: target})
    unrelated = {
        "train": call("train_ticket_search", departure="Absent", destination="Nowhere", date="2025-02-01"),
        "flight": call("flight_search_recommend", departure="Absent", destination="Nowhere"),
        "hotel": call("hotel_search_recommend", city_name="Ulaanbaatar", key_words=[target]),
        "attraction": call("attractions_search_recommend", city_name="Ulaanbaatar", key_words=[target]),
    }
    with pytest.raises(ValueError, match=rf"L01\[2\].*{key}="):
        replay(unrelated[kind], detail, prompt=f"Check {target}-extra.")
    assert target in replay(detail, prompt=f"Check {target}.").trace[0].output


def test_attraction_search_exposes_the_venue_but_only_details_supply_the_ticket(vita):
    states, replay = vita
    ota = states["ota"]
    venue = next(iter(ota["attractions"].values()))
    ticket = venue["products"][0]
    search = call("attractions_search_recommend", city_name=venue["location"]["address"],
                  key_words=[venue["attraction_name"]])
    detail = call("get_ota_attraction_info", attraction_id=venue["attraction_id"])
    order = call("create_attraction_order", attraction_id=venue["attraction_id"], ticket_id=ticket["product_id"],
                 user_id=ota["user_id"], date=ticket["date"], quantity=1)
    with pytest.raises(ValueError, match="ticket_id=.*get_ota_attraction_info"):
        replay(search, order)
    assert replay(search, detail, dict(order, turn=2)).final_diff


def test_ota_search_hides_the_product_and_a_later_lookup_is_too_late(vita):
    states, replay = vita
    ota = states["ota"]
    train = next(iter(ota["trains"].values()))
    seat = train["products"][0]
    search = call("train_ticket_search", departure=train["departure_city"],
                  destination=train["arrival_city"], date=seat["date"])
    detail = call("get_ota_train_info", train_id=train["train_id"])
    order = call("create_train_order", train_id=train["train_id"], seat_id=seat["product_id"],
                 user_id=ota["user_id"], date=seat["date"], quantity=1)
    with pytest.raises(ValueError, match="seat_id=.*get_ota_train_info"):
        replay(search, order, detail)
    assert replay(search, detail, dict(order, turn=2)).final_diff
    hotel = next(iter(ota["hotels"].values()))
    room = hotel["products"][0]["product_id"]
    book = call("create_hotel_order", hotel_id=hotel["hotel_id"], room_id=room, user_id=ota["user_id"])
    with pytest.raises(ValueError, match="room_id=.*get_ota_hotel_info"):
        replay(book, prompt=f"Book {hotel['hotel_id']}.")
    assert replay(book, prompt=f"Book {hotel['hotel_id']}, room {room}.").final_diff


def test_instore_product_results_supply_both_shop_and_product(vita):
    states, replay = vita
    instore = states["instore"]
    shop = next(s for s in instore["shops"].values() if s["enable_book"] and s["products"])
    product = shop["products"][0]
    args = dict(shop_id=shop["shop_id"], user_id=instore["user_id"])
    book = call("instore_book", **args, time="2025-01-02 15:00:00")
    package = call("create_instore_product_order", **args, product_id=product["product_id"])
    shops = call("instore_shop_search_recommend", keywords=[shop["shop_name"]])
    products = call("instore_product_search_recommend", keywords=[product["name"]])
    with pytest.raises(ValueError, match="shop_id=.*instore_shop_search_recommend"):
        replay(book)
    with pytest.raises(ValueError, match="product_id=.*instore_product_search_recommend"):
        replay(shops, package)
    assert replay(products, book).final_diff
    assert replay(products, package).final_diff


def test_delivery_needs_each_product_but_one_store_detail_can_expose_them_all(vita):
    states, replay = vita
    delivery = states["delivery"]
    store = next(iter(delivery["stores"].values()))
    first = store["products"][0]["product_id"]
    search = call("delivery_store_search_recommend", keywords=[store["name"]])
    detail = call("get_delivery_store_info", store_id=store["store_id"])
    order = call("create_delivery_order", user_id=delivery["user_id"], store_id=store["store_id"],
                 product_ids=[first, "N-2"], product_cnts=[1, 1], address=store["location"]["address"],
                 dispatch_time="2025-01-02 12:00:00")
    with pytest.raises(ValueError, match="product_ids='N-2'"):
        replay(search, order, prompt=f"Order {first} with extra noodles.")
    with pytest.raises(ValueError, match="product_id='N-2'"):
        replay(search, call("get_delivery_product_info", product_id="N-2"))
    assert replay(search, detail, order).final_diff
