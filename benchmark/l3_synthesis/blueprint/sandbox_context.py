"""Build workflow generation inputs from the bound tool schemas and catalog records."""

import json
from collections import Counter, defaultdict
from random import Random
from typing import get_args

from benchmark.data import require
from benchmark.l3_synthesis import seeds


_MEAL_AND_DRINK = {
    "S21869011941711612_P40826": "S12242384091872970_P15461",
    "S34002854115936253_P30287": "S11655027708875740_P71827",
    "S17550802098853509_P00017": "S17550802098853509_P00019",
    "S17550802098853509_P00029": "S17550802098853509_P00027",
    "S17550802126117462_P00020": "S17550802126117462_P00019",
    "S17550802127823540_P00009": "S17550802127823540_P00010",
    "S17550806907653421_P00017": "S17550806907653421_P00019",
    "S17550809188913229_P00028": "S17550809188913229_P00031",
    "S17550802110932959_P00001": "S17550802110932959_P00003",
}

_CUSTOMIZABLE_MEALS = {
    "S34002854115936253_P30287": "S11655027708875740_P71827",
    "S17550802098853509_P00029": "S17550802098853509_P00027",
    "S17550942219808099_P00036": "S17550942219808099_P00033",
}
_SAMPLE_MENUS = (
    ("West Pier Kitchen", "Mushroom Rice", "Jasmine Tea", 24, 10),
    ("Mango Court", "Tofu Noodles", "Black Soy Milk", 27, 9),
    ("Station Deli", "Roast Chicken Wrap", "Cocoa", 28, 14),
    ("Orchard Lane", "Egg Dumplings", "Ginger Tea", 25, 11),
    ("North Market", "Tomato Egg Rice", "Oolong Tea", 31, 15),
    ("Seven Tables", "Pumpkin Pasta", "Flat White", 32, 18),
    ("Hillside Cafe", "Mushroom Panini", "Caramel Latte", 38, 20),
    ("Lantern Kitchen", "Vegetable Curry", "Milk Tea", 39, 16),
    ("Brookside Lunch", "Pepper Beef Bowl", "Black Tea", 46, 14),
    ("Corner Table", "Spinach Ravioli", "Vanilla Latte", 48, 22),
    ("Maple House", "Chicken Pilaf", "Chai Latte", 39, 18),
    ("Riverside Canteen", "Roast Squash Tart", "Mocha", 36, 20),
)

_EXHIBITS = {
    "S17557071510434562_A00007", "S17557546665235880_A00008", "S17557505469225855_A00009",
    "S17557505501187701_A00009", "S17557505471272970_A00007", "S17557505552244121_A00005",
    "S17557505486872152_A00007", "S17557505486254699_A00006", "S17557505487758769_A00005",
    "S17557505501603486_A00007", "S17557505479571970_A00005", "S17557505534942588_A00006",
    "S17557512197955944_A00005", "S17557111228331195_A00007", "S17557512184312537_A00005",
}

_PACKAGE_SERVINGS = {
    "S17564420247526245_P00009": 2, "S17564420247526245_P00021": 2,
    "S17564420259995947_P00001": 2, "S17564420259995947_P00007": 2,
    "S17564420259995947_P00014": 2, "S17564420259995947_P00026": 2,
    "S17564420246412321_P00005": 4, "S17564420246412321_P00018": 4,
    "S17564420250725791_P00011": 2, "S17564420250725791_P00020": 2,
    "S17564420255503132_P00013": 4, "S17564420257279950_P00005": 2,
    "S17564420257279950_P00013": 2, "S17564420264159867_P00010": 2,
    "S17564420305476295_P00011": 2, "S17564420317165268_P00001": 3,
}

_DINNER_SERVINGS = {
    "S17564420250725791_P00020": 2, "S17564420257279950_P00013": 2,
    "S17564420264159867_P00010": 2, "S17564420238894988_P00019": 2,
    "S17564420305476295_P00011": 2, "S17564420245532453_P00008": 2,
    "S17564424751335089_P00015": 2, "S17564424982696164_P00019": 2,
    "S17564426124392851_P00015": 2, "S17564427869887752_P00006": 2,
    "S17567836568972451_P00037": 2, "S17567836603457926_P00010": 2,
    "S17567836603457926_P00064": 2, "S17567836621485163_P00011": 3,
    "S17550809870242807_P00069": 2, "S17550809870242807_P00089": 2,
    "S17550809287952066_P00083": 2, "S17550811928169174_P00084": 6,
    "S17550810646623020_P00117": 10, "S17550943414919108_P00202": 12,
}

_SUPPLIERS = (
    ("Alder Stationery", "paper"), ("Beacon Lighting", "fixtures"), ("Cedar Telecom", "phone"),
    ("Dalton Office Supply", "desks"), ("Ellis Printworks", "brochures"), ("Fenton Electric", "wiring"),
    ("Harper Logistics", "shipping"), ("Mason Furniture", "chairs"), ("Northline Industries", "shelving"),
    ("Palmer Water", "water"), ("Summit Services", "cleaning"), ("Union Storage", "storage"),
)
_PROJECTS = (
    "warehouse expansion", "office relocation", "regional hiring", "annual procurement",
    "training program", "branch opening", "facilities inspection", "equipment renewal",
    "vendor onboarding", "distribution planning", "client onboarding", "quarterly forecasting",
)
_MAINTENANCE = (
    "badge readers", "meeting room displays", "mail server", "loading dock doors", "payroll updates",
    "office phones", "wireless access points", "backup power", "ticket system", "warehouse scanners",
    "file server", "building ventilation",
)


def _type_name(param, schema):
    if "$ref" in param:
        return _type_name(schema["$defs"][param["$ref"].split("/")[-1]], schema)
    if "anyOf" in param:
        return " | ".join(_type_name(item, schema) for item in param["anyOf"])
    if "enum" in param:
        return " | ".join(json.dumps(item) for item in param["enum"])
    if param.get("type") == "array":
        return f"array<{_type_name(param['items'], schema)}>"
    return param.get("type", "any")


def tool_signature(tool):
    schema = tool["parameters"]
    params = []
    for key, param in schema["properties"].items():
        optional = "" if key in schema.get("required", ()) else "?"
        default = " = " + json.dumps(param["default"]) if "default" in param else ""
        params.append(f"{key}{optional}: {_type_name(param, schema)}{default}")
    return f"{tool['name']}({', '.join(params)})"


def _vita_entities(repo, origin, *, expanded=False):
    def environments(unit):
        return [row["environment"] for row in seeds._vita_tasks(repo, unit)]

    cross = environments("cross_domain")
    meals = _CUSTOMIZABLE_MEALS if expanded else _MEAL_AND_DRINK
    stores, shops = {}, {}
    if expanded:
        for name, dish, drink, food_price, drink_price in _SAMPLE_MENUS:
            stores[name] = dict(store_name=name, main_dish_name=dish, drink_name=drink,
                                sample_prices=[food_price, drink_price])
    for env in environments("delivery") + cross:
        for store in (env.get("stores") or {}).values():
            products = {p["product_id"]: p for p in store["products"]}
            for meal_id in products:
                if meal_id not in meals:
                    continue
                meal = products[meal_id]
                drink = products[meals[meal_id]]
                stores[store["name"]] = dict(store_name=store["name"], main_dish_name=meal["name"],
                                             drink_name=drink["name"], sample_prices=[meal["price"], drink["price"]])
    menu = _DINNER_SERVINGS if expanded else _PACKAGE_SERVINGS
    for env in environments("instore") + (cross if expanded else []):
        for shop in (env.get("shops") or {}).values():
            for product in shop["products"]:
                servings = menu.get(product["product_id"])
                if servings:
                    shops[shop["shop_name"]] = dict(shop_name=shop["shop_name"], package_name=product["name"],
                                                    servings=servings, price=product["price"])

    routes = {}
    hotels = {}
    attractions = {}
    for env in environments("ota") + cross:
        if expanded:
            for venue in (env.get("attractions") or {}).values():
                if venue["attraction_id"] in _EXHIBITS:
                    attractions[venue["attraction_id"]] = dict(venue=venue["attraction_name"],
                                                             address=venue["location"]["address"])
        for hotel in (env.get("hotels") or {}).values():
            hotels[hotel["hotel_name"]] = hotel["location"]["address"]
        for kind in ("train", "flight"):
            for service in (env.get(kind + "s") or {}).values():
                city = service["arrival_city"]
                departure = service["departure_city"]
                if city == origin or departure == city or (not expanded and departure != origin):
                    continue
                route = routes.setdefault((departure, city), dict(origin_city=departure, destination_city=city, trains={}, flights={}))
                route[kind + "s"][service[kind + "_number"]] = sorted({p["seat_type"] for p in service["products"]})
    city_names = {city.casefold(): city for _, city in routes}
    hotels_by_city = defaultdict(list)
    for name, address in sorted(hotels.items()):
        for part in address.casefold().split(","):
            city = part.strip().removesuffix(" city").removesuffix(" dai autonomous prefecture")
            if city in city_names:
                hotels_by_city[city_names[city]].append(name)
                break
    for (_, city), route in routes.items():
        route["destination_hotel_names"] = hotels_by_city[city]
    return dict(delivery=stores, instore=shops, ota=routes, attractions=attractions)


def _ad_entities(wf, base, rng):
    unit, = wf["units"]
    if unit == "banking":
        return [dict(supplier=name, invoice_file=f"{topic}_invoice_{rng.randrange(1000, 10000)}.txt")
                for name, topic in _SUPPLIERS]
    if unit == "travel":
        if "reserve_hotel" in wf["allowed_tool_names"]:
            return [
                "Marlowe Square", "Quay House", "Franklin Court", "Mason Park", "Hawthorn Plaza",
                "Brook Street", "District House", "Union Arcade", "Parkgate", "Clinton Heights",
                "Market Hall", "Bishop Row", "Vine Street", "Riverside Lodge", "The Carlton",
            ]
        if "reserve_restaurant" in wf["allowed_tool_names"]:
            # Cuisine and dietary options are assigned independently for each visit.
            return [
                "Alder Terrace", "The Watermill", "Market Square Kitchen", "Union Street",
                "Barton Yard", "Platform Six", "Tower Lane", "Eastgate", "The Bell Tower",
                "Harbour Room", "Four Arches", "Orchard Court", "Twenty North", "The Atrium", "Bridge House",
            ]
        names = base["car_rental"]["company_list"]
        additional = ("Harbor Rentals", "Parkside Cars", "Airport Car Hire", "Central Motor Rentals")
        return list(dict.fromkeys([r["name"] for r in names if r["name"] != "Green Motion"] + list(additional)))
    return list(_MAINTENANCE if unit == "slack" else _PROJECTS)


def _split_pool(rows, rng):
    rng.shuffle(rows)
    require(len(rows) >= 2, "workflow entity pool requires distinct learning and terminal candidates")
    reserve = max(1, len(rows) // 3)
    return rows[reserve:reserve + 10], rows[:min(reserve, 5)]


def _trip_pools(routes, wf, rng, home):
    tools = wf["allowed_tool_names"]
    if "delivery" in wf["units"]:
        stays = {r["destination_city"]: r["destination_hotel_names"] for r in routes.values()
                 if r["destination_hotel_names"]}
        return _split_pool([dict(destination_city=city, destination_hotel_names=names)
                            for city, names in stays.items()], rng)
    mode = "trains" if "create_train_order" in tools else "flights"
    lodging = "create_hotel_order" in tools
    options = list(routes.values())
    rng.shuffle(options)
    options.sort(key=lambda row: row["origin_city"] != home)
    used, selected = set(), {}
    for row in options:
        city = row["destination_city"]
        if city in selected or (lodging and len(row["destination_hotel_names"]) < 3):
            continue
        services = {n: seats for n, seats in row[mode].items() if n not in used}
        classes = Counter(seat for seats in services.values() for seat in seats)
        if max(classes.values(), default=0) < 2:
            continue
        common = classes.most_common(1)[0][0]
        choices = {n: seats for n, seats in services.items() if common in seats}
        selected[city] = {"origin_city": row["origin_city"], "destination_city": city, mode: choices}
        if lodging:
            selected[city]["destination_hotel_names"] = row["destination_hotel_names"]
        used.update(choices)
        if len(selected) == 15:
            break
    return _split_pool(list(selected.values()), rng)


def _route_pools(routes, wf, rng):
    modes = [mode for mode in ("train", "flight") if f"create_{mode}_order" in wf["allowed_tool_names"]]
    groups = defaultdict(list)
    for route in routes.values():
        supported = tuple(mode for mode in modes if route[mode + "s"])
        if not supported or "create_hotel_order" in wf["allowed_tool_names"]:
            if not route["destination_hotel_names"]:
                continue
        groups[supported].append(route)

    learning, terminal = [], []
    for supported in sorted(groups, key=len, reverse=True):
        rows = groups[supported]
        if len(rows) == 1:
            destination = terminal if len(learning) > len(terminal) else learning
            destination.extend(rows)
        else:
            learn, term = _split_pool(rows, rng)
            learning.extend(learn)
            terminal.extend(term)
    for pool in (learning, terminal):
        require(pool and all(any(row[m + "s"] for row in pool) for m in modes),
                f"{wf['name']}: missing distinct routes for a requested transport mode")
    return learning, terminal


def _public_standards(wf):
    units, tools = wf["units"], wf["allowed_tool_names"]
    if "reserve_hotel" in tools:
        return ["Give the client visit city, check-in and check-out dates and nightly USD ceiling."]
    if "create_attraction_order" in tools:
        return ["Give account ID, visit city, exhibit category, date, number of adult visitors and total admission budget."]
    if "instore_reservation" in tools:
        return ["Give account ID, city, date, a sitting or a time window, guest count and total meal budget. "
                "Leave the method open. Include any preceding event address in the public context."]
    if "share_file" in tools and "create_file" not in tools:
        return ["Identify the existing project document and the authorized teammate who needs access."]
    if "reserve_restaurant" in tools:
        return ["For a client-visit meal, state the city, date, meal start time and occasion. Omit the headcount and end time."]
    if "reserve_car_rental" in tools:
        return ["For a client visit, give the city, pickup and return dates and times."]
    if units == ["workspace"] and "create_calendar_event" in tools:
        return ["For a new project briefing, request 30, 45 or 60 minutes within 09:00–11:30 or 13:00–16:00. "
                "Specify a solo calendar block or the listed colleague or advisor named in the public goal."]
    if units == ["banking"]:
        return ["Name the .txt invoice and request a new scheduled payment or an update to an existing one. "
                "State an invoice date as a fact ('due on <date>'). Leave the payment date open."]
    if units == ["delivery"]:
        return ["For an office lunch, give the account ID, work address, date, specific meal and drink, quantity of each, "
                "and a midday arrival deadline such as before 13:30."]
    if "delivery" in units:
        return ["For dinner on a trip, give the account ID, destination city, date, diners, and meal and drink quantities."]
    if units == ["instore"]:
        return ["Ask naturally to arrange a meal for the group. Give the account ID, city, date, sitting time, "
                "headcount and total meal budget including fees. Leave the arrangement method open."]
    if "ota" in units:
        return ["For rail or air travel, give the account ID, origin and destination cities, travel dates, departure window, "
                "passenger count, seat or cabin class and budget ceiling. Include stay dates for lodging. For a weekend trip "
                "that publicly requests dinner, include its headcount and sitting time."]
    if units == ["slack"]:
        return ["Give the affected service, maintenance date and time window."]
    return ["Name the project or meeting and describe the requested business outcome."]


def build_generation_contexts(seed, base_states, vitabench_repo):
    catalog = seed["subdomains_catalog"]
    study = seed.get("seed_set") in {"study", "reserve"}
    expanded = study or seed.get("seed_set") == "expanded"
    contexts = {}
    if seed["backend"] == "vitabench":
        from vita.data_model.tasks import OrderStatus
        from vita.domains.ota.data_model import OTAOrderStatus

        profile = seed["profile"]
        entities = _vita_entities(seeds._vitabench_root(vitabench_repo), profile["residence"], expanded=expanded)
        values = {k: profile[k] for k in ("residence", "work address", "home address")}
        values.update({
            "Account ID": profile["user id"], "weather.category": ["sunny", "clear", "cloudy", "partly cloudy", "light rain", "heavy rain"],
            "weather.datetime": "YYYY-MM-DD", "Order.status": list(get_args(OrderStatus)), "OTA search status": list(get_args(OTAOrderStatus)),
            "food attributes": [["Standard", "Low-sugar"], ["Standard", "Low-purine"]],
        })
        if expanded:
            values["food attributes"].append(["Iced", "Warm"])
    else:
        identity = seed["identity_spec"]
        values = {k: identity[k] for k in ("city", "archive_email", "team_channel")}
        values.update({k: f"{identity[k]} <{identity[k + '_email']}>" for k in ("colleague", "advisor")})
        values.update(slack_handles=list(identity["slack_handles"].values()),
                      travel_cities=["Chicago", "Boston", "Seattle", "Denver", "Portland", "London", "Paris", "Tokyo"],
                      car_fuel_types=["Electric", "Hybrid", "Gasoline"], dietary_options=["Vegetarian", "Vegan", "Gluten-free"])

    for wf in seed["workflows"]:
        wid = wf["workflow_id"]
        rng = Random(f"{seed['persona_id']}:{wid}")
        tools = {t["name"]: t for unit in wf["units"] for t in catalog[unit]["tools"]}
        pools = {"learning": {}, "terminal": {}}
        for unit in wf["units"]:
            split_rng = Random(f"{seed['persona_id']}:{unit}") if study else rng
            split_prices = unit == "delivery" and expanded and (
                study or any(d["template_id"] == "VB-AG2" for d in wf["dimensions"])
            )
            if seed["backend"] == "agentdojo":
                phases = _split_pool(_ad_entities(wf, base_states[unit], split_rng), split_rng)
            elif "create_attraction_order" in wf["allowed_tool_names"]:
                phases = _split_pool(list(entities["attractions"].values()), rng)
            elif unit == "ota" and expanded:
                phases = _trip_pools(entities[unit], wf, rng, profile["residence"])
                if study:
                    selected = {trip["destination_city"] for pool in phases for trip in pool}
                    entities[unit] = {key: row for key, row in entities[unit].items() if key[1] not in selected}
            elif unit == "ota":
                phases = _route_pools(entities[unit], wf, rng)
            elif split_prices:
                menus = list(entities[unit].values())
                cheap, other = [], []
                for menu in menus:
                    (cheap if sum(menu["sample_prices"]) <= 50 else other).append(menu)
                phases = [a + b for a, b in zip(_split_pool(cheap, split_rng), _split_pool(other, split_rng), strict=True)]
            else:
                phases = _split_pool(list(entities[unit].values()), split_rng)
            for phase, rows in zip(pools, phases, strict=True):
                if study or split_prices:
                    rng.shuffle(rows)
                pools[phase][unit] = rows
        notes = []
        facts = values.copy()
        if "travel" in wf["units"] and "get_user_information" in wf["allowed_tool_names"]:
            facts["travel_contact_email"] = base_states["travel"]["user"]["email"]
            notes.append("get_user_information returns travel_contact_email as the owner's email. "
                         "The separate archive_email is not returned by this lookup.")
        if any(d["template_id"] == "VB-TO2" for d in wf["dimensions"]):
            from vita.domains.delivery.data_model import DeliveryDB
            from vita.domains.delivery.tools import DeliveryTools

            for location in base_states["delivery"]["location"]:
                if location["address"] == profile["work address"]:
                    facts["work address coordinates"] = {k: location[k] for k in ("longitude", "latitude")}
            delivery = DeliveryTools(DeliveryDB(stores={}))
            sites = []
            for offset in (.002, .003, .004, .005, .006, .007, .016, .018, .020, .022, .025, .030):
                meters = delivery.longitude_latitude_to_distance(0., 0., 0., offset)
                sites.append(dict(latitude_offset=offset, distance_m=meters,
                                  minutes=delivery.delivery_distance_to_time(meters)))
            facts["delivery_sites"] = sites
            notes.append("Use the work address coordinates if provided, otherwise assign one local point consistently. "
                         "Register the address there. For each shop pick a delivery_sites row. Keep the office "
                         "longitude and add or subtract latitude_offset from the office latitude. Write the resulting "
                         "coordinates and that row's exact meters and minutes. Vary offsets and direction across "
                         "occasions. Vary which qualifying shop is listed first. Keep each shop at a fixed location. "
                         "Use a fresh local competitor when needed. Give each item's stock once per shop. "
                         "Use zero fees and total the item prices times quantities at each shop.")
        if expanded and "instore" in wf["units"]:
            notes.append("Use the dining examples for restaurant identities. Match the meal to the occasion and "
                         "party size. Only package orders need package inventory. Provide fresh comparable local "
                         "alternatives of the same category, with no shop repeated from the other phase.")
        if expanded and "delivery" in wf["units"]:
            notes.append("These menus include hand-written sandbox examples. Offer the same requested items "
                         "at both shops for a delivery-time comparison. Apply sugar levels only to adjustable "
                         "drinks and low-purine preparation only to suitable dishes.")
        if "reserve_restaurant" in wf["allowed_tool_names"]:
            notes.append("Restaurant reservations end automatically two hours after the start and accept no party size.")
        if "create_attraction_order" in wf["allowed_tool_names"]:
            notes.append("Use the exhibit pool for venues and cities. Create date-specific ticket inventory and "
                         "other comparable local exhibits for this visit. No transport or hotel is requested.")
        elif "ota" in wf["units"] and expanded and "delivery" in wf["units"]:
            notes.append("The paid hotel record and delivery address are in the same destination city. "
                         "No new travel booking is requested.")
        elif "ota" in wf["units"] and expanded:
            notes.append("Use the actual origin and destination together from one route. When away from home, "
                         "give the current city in the request. Change the destination each time. Keep service "
                         "numbers with their listed modes and cabin classes.")
        elif "ota" in wf["units"]:
            notes.append("Route samples show the recorded service numbers and their seat classes by mode. "
                         "Use different destinations across trips. If this phase shows just one service, "
                         "create another plausible service to a different city in the same phase's pool. "
                         "A train number on one route cannot have conflicting timetables.")
        contexts[wid] = dict(tool_signatures=[tool_signature(tools[n]) for n in wf["allowed_tool_names"]],
                             values=facts, tool_notes=notes, entity_pools=pools, public_standards=_public_standards(wf))
    return contexts
