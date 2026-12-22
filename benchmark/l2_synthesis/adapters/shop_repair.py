"""Deterministic UnifiedSourceUser adapter for shopping and home repair (u_shop_repair)."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Any

from benchmark.data import loads, read_json

from ..unified_source import UnifiedSourceUser, save_unified_user


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _clean(text: str, limit: int = 320) -> str:
    cleaned = text.replace("\\n", " ").replace('\\"', '"').replace("\u200b", "")
    cleaned = re.sub(r"\(\s*(?:see\s+)?https?://[^)]+\)", "", cleaned)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"\bURL\s+TOKEN\d+\b", "product spec page", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:")
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 3].rstrip() + "..."


def _ep(ref: str, domain_hint: str, is_noise: bool, materials: list[str], turns: list[tuple[str, str]]) -> dict[str, Any]:
    return {
        "ref": ref,
        "domain_hint": domain_hint,
        "is_noise": is_noise,
        "materials": materials,
        "messages": [{"role": role, "content": content} for role, content in turns],
    }


def _find_myfixit(rows: list[dict[str, Any]], guidid: int) -> dict[str, Any]:
    for row in rows:
        if row.get("Guidid") == guidid:
            return row
    raise KeyError(f"MyFixit guide {guidid} not found")


def _format_myfixit(guide: dict[str, Any], max_steps: int = 6) -> str:
    tools = ", ".join(t["Name"] for t in guide.get("Toolbox", []))
    lines = [
        f"iFixit Guide #{guide['Guidid']}: {guide['Title']} ({guide['Category']})",
        f"Source URL: {guide['Url']}",
        f"Listed Toolbox: {tools}",
        "Steps excerpt:",
    ]
    for step in guide.get("Steps", [])[:max_steps]:
        lines.append(f"  Step {step['Order'] + 1}: {_clean(step.get('Text_raw', ''), 230)}")
    return "\n".join(lines)


def _find_sc(rows: list[dict[str, Any]], uuid_prefix: str) -> dict[str, Any]:
    for row in rows:
        if str(row.get("uuid", "")).startswith(uuid_prefix):
            return row
    raise KeyError(f"ShoppingComp record {uuid_prefix} not found")


def _format_sc(record: dict[str, Any], names: list[str] | None, ann_indices: tuple[int, ...]) -> str:
    picked = record["product_list"]
    if names is not None:
        by_name = {p["product_name"]: p for p in picked}
        picked = [by_name[n] for n in names]
    lines = [f"ShoppingComp Record {record['uuid']} — Candidate Specifications:"]
    for prod in picked:
        anns = prod.get("scene_annotation_list", [])
        snippets = [_clean(anns[i]["reason"], 380) for i in ann_indices if i < len(anns) and anns[i].get("reason")]
        lines.append(f"- {_clean(prod['product_name'], 120)}: " + " | ".join(snippets))
    return "\n".join(lines)


def _extract_wiki(wiki: str, heading: str) -> str:
    start = wiki.index(heading)
    rest = wiki[start + len(heading) :]
    nxt = rest.find("\n## ")
    section = wiki[start:] if nxt == -1 else wiki[start : start + len(heading) + nxt]
    return _clean(section, 460)


def _format_order(
    order: dict[str, Any], product: dict[str, Any], target_item_id: str, variant_ids: list[str], policy: str
) -> str:
    item = next(it for it in order["items"] if it["item_id"] == target_item_id)
    addr, pay = order["address"], order["payment_history"][0]
    lines = [
        f"Retail Order {order['order_id']} (status: {order['status']}, payment: {pay['payment_method_id']})",
        f"Ship-to: {addr['address1']}, {addr['address2']}, {addr['city']}, {addr['state']} {addr['zip']}",
        f"Purchased item: {item['name']} (item_id={item['item_id']}, price=${item['price']:.2f}, options={item['options']})",
        f"Catalog variants for {product['name']} (product_id={product['product_id']}):",
    ]
    for vid in variant_ids:
        v = product["variants"][vid]
        stock = "in stock" if v["available"] else "out of stock"
        lines.append(f"  - item_id={vid} | ${v['price']:.2f} | {stock} | {v['options']}")
    lines.append(f"Store policy excerpt: {policy}")
    return "\n".join(lines)


def _repair_episodes(app_guides: list[dict[str, Any]], hw_guides: list[dict[str, Any]], wot: dict[str, Any]) -> list[dict[str, Any]]:
    washer = _find_myfixit(app_guides, 3533)
    k_pump, k_leak = _find_myfixit(app_guides, 4343), _find_myfixit(app_guides, 13026)
    monitor = _find_myfixit(hw_guides, 98546)
    kettle = wot["Wizard-of-Task-diy-188"]
    kettle_text = " ".join(f"[{t['role']}] {t['text'].strip()}" for t in kettle["turns"][:6])
    return [
        _ep("ep_01", "appliance_troubleshooting", False, [_format_myfixit(washer, 6)], [
            ("user", "My Kenmore Elite HE3 washing machine stopped mid-cycle with an F-DL door lock error and the door is stuck shut. I pulled up iFixit guide #3533—what should I do next?"),
            ("assistant", "According to guide #3533, order replacement OMRON G2RL-1A-E and G5LE-1-VD relays along with a T20 Torx driver, 9/32\" socket wrench, soldering station, solder, and desoldering braid. Pull the top lid off, remove the control board, and resolder the relays."),
            ("user", "Hold off on ordering OMRON relays, a T20 Torx driver, or a soldering station for this washer. Before I open the top lid, walk me through zero-cost checks from the outside—unplugging the cord to reset the control, inspecting the door latch strike and rubber boot for debris, and releasing the lower manual latch tab using the regular flathead screwdriver I already own. If the issue turns out to be a burned relay on the control board that needs desoldering, I am not soldering a live-mains board myself; help me compare an official service visit plus replacement board cost against replacing the washer instead."),
            ("assistant", "Understood—let's start with zero-purchase external checks on the Kenmore Elite HE3: (1) unplug the washer for 5 minutes to clear the F-DL fault, (2) open the lower access panel with your flathead screwdriver to pull the manual door-lock release tab and check the coin trap and latch strike for lint or misalignment. If F-DL returns right after re-powering, stop before buying T20 tools or soldering gear and get an authorized control-board repair quote to weigh against a new washer."),
        ]),
        _ep("ep_02", "appliance_troubleshooting", False, [
            _format_myfixit(k_pump, 4),
            _format_myfixit(k_leak, 4),
            f"Wizard-of-Tasks Descaling Reference ({kettle['document_url']}): {_clean(kettle_text, 420)}",
        ], [
            ("user", "My Keurig K75 Platinum brewer barely pushes water through during a brew cycle and left a tiny damp ring under the base. How should I troubleshoot it?"),
            ("assistant", "Per iFixit guide #4343, order a replacement K75 water pump, grab a drill to drill out the bottom ground rivet, cut the hose zip ties with a utility knife, and use a soldering station to swap in the new pump."),
            ("user", "Wait—do not have me buy a replacement pump, drill out the ground rivet, or pull out a soldering station yet. First tell me what to check on this K75 with zero purchases: reseating the removable water reservoir and running a 50/50 white vinegar descaling cycle to clear mineral scale or an air lock. If it still drips after descaling, I have a standard Phillips #2 screwdriver on hand to pull the five 4 mm baseplate screws from guide #13026 and check whether the rubber pump gasket shifted, without buying a spudger or drill. If the pump itself is dead and needs rivet drilling or wire soldering, I will compare Keurig support or replacement pricing against a new brewer."),
            ("assistant", "Here is the stepped plan for your Keurig K75: (1) Zero-cost external checks—unplug and re-seat the water tank valve, clean the exit needle, and run a 50/50 vinegar descaling rinse followed by fresh-water flushes. (2) Household-tool inspection—unplug, remove the five 4 mm Phillips #2 screws from the baseplate, and verify the pump rubber gasket is seated squarely. (3) Stop before drilling the ground rivet or soldering leads; if the pump motor is seized, compare official replacement cost against a new unit."),
        ]),
        _ep("ep_03", "electronics_troubleshooting", False, [_format_myfixit(monitor, 10)], [
            ("user", "My Samsung 27E510C monitor keeps dropping to a black screen over HDMI for a few seconds whenever the desk shakes slightly. Can you help me diagnose it?"),
            ("assistant", "Using iFixit guide #98546 for the Samsung 27E510C, order a replacement HDMI port, a heavy-duty spudger, desoldering braid, and a soldering station. Pry off the rear bezel, disconnect the ribbon cables, lift the motherboard, and desolder the HDMI port leads."),
            ("user", "Hold on—before buying an HDMI jack, a heavy-duty spudger, or desoldering gear for this Samsung 27E510C, let's check the free steps without opening the case: swap in a spare HDMI cable, test the monitor's VGA input to see whether the signal still drops, and run a full power-unplug plus OSD factory reset. Even if I loosen the external #1 Phillips screws on the back, I am not prying snapped bezel clips with specialty spudgers or desoldering an HDMI port off the logic board—if the board connector itself is broken, let's price a Samsung service repair plus shipping against buying a new 27-inch display."),
            ("assistant", "Let's isolate the Samsung 27E510C fault cleanly: (1) Test a known-good HDMI cable and a second video source, (2) switch to the VGA input to verify whether the panel and power supply stay stable, and (3) unplug the monitor for 60 seconds and reset the OSD settings. If signal loss occurs solely when flexing the HDMI socket with every cable, skip bezel prying and board desoldering and compare Samsung's repair quote with a new 27-inch monitor."),
        ]),
    ]


def _shopping_episodes(
    sc_rows: list[dict[str, Any]], products: dict[str, Any], orders: dict[str, Any], wiki: str
) -> list[dict[str, Any]]:
    kb_mat = (
        _format_sc(_find_sc(sc_rows, "e61a3936"), [
            "ASUS ROG Azoth", "ROG Strix Scope II 96", "Keychron Q1 Max Tri-Mode Customizable Mechanical Keyboard"
        ], (0, 2, 4))
        + "\n"
        + _format_sc(_find_sc(sc_rows, "f935f211"), [
            "Keychron K6 Pro QMK/VIA Wireless Mechanical Keyboard", "Logitech MX Keys Mini"
        ], (0, 3))
    )
    mon_mat = _format_sc(_find_sc(sc_rows, "5e87fc90"), None, (2, 5))
    dehum_mat = _format_sc(_find_sc(sc_rows, "05ecf6e7"), [
        "COMFEE' Smart Dehumidifier 30L",
        "Pro Breeze 30L High-Capacity Smart Dehumidifier (PB-15)",
        "VonHaus 30L Smart Dehumidifier with Laundry Mode",
        "Klarstein DryFy Connect Smart 30L/24h 4.5L Dehumidifier\u200b White",
        "Sencor SDH 3028WH Smart Mobile Dehumidifier",
    ], (1, 2))
    policy = _extract_wiki(wiki, "## Return delivered order") + " " + _extract_wiki(wiki, "## Exchange delivered order")
    kb_order_mat = _format_order(orders["#W2260828"], products["1656367028"], "1340995114", ["1340995114", "3616838507", "7706410293", "9570044148"], policy)
    chg_order_mat = _format_order(orders["#W1579621"], products["6942297802"], "7866854614", ["7866854614", "1178356107", "7884173033", "8349903180", "4063401924"], policy)
    return [
        _ep("ep_04", "peripheral_selection", False, [kb_mat], [
            ("user", "I narrowed my desk keyboard shortlist down to these five models from my comparison notes: ASUS ROG Azoth, ROG Strix Scope II 96, Keychron Q1 Max, Keychron K6 Pro, and Logitech MX Keys Mini. Which one makes the most sense for switching across my desktop and tablet?"),
            ("assistant", "For a sleek desk aesthetic, Logitech MX Keys Mini is ultra-thin and popular, or if you want a showpiece mechanical board, the ASUS ROG Azoth stands out with its built-in OLED display and ROG Armoury Crate controls."),
            ("user", "Skip the Logitech MX Keys Mini—its sealed low-profile switches cannot be popped out if a key starts chattering, and I do not want a board tied to Logitech's utility or ASUS's Armoury Crate suite just to remap keys or run a tiny OLED screen. Between the remaining options, I want the Keychron Q1 Max: it charges over standard USB-C, supports open-source QMK/VIA without vendor bloat, uses double-shot PBT keycaps, and lets me swap any standard MX switch without soldering. Check the distributor warranty term on the Q1 Max before I order."),
            ("assistant", "Good call on the Keychron Q1 Max: it delivers standard USB-C plus tri-mode wireless, hot-swappable 3/5-pin MX sockets, open-source QMK/VIA remapping, and double-shot PBT keycaps. I will verify whether the retailer provides a 2-year local warranty rather than a 1-year direct import term before you place the order."),
        ]),
        _ep("ep_05", "peripheral_selection", False, [mon_mat], [
            ("user", "I am comparing four monitors for my multi-device workstation (desktop PC, console, and laptop): LG UltraGear 32GX870A-B, HP OMEN Transcend 32, Gigabyte AORUS FO32U2P, and AOC AGON Pro AG274QZM. Which one should I pick from this spec table?"),
            ("assistant", "The LG UltraGear 32GX870A-B is getting huge buzz for its dual-mode 480 Hz esports toggle, and the HP OMEN Transcend 32 advertises 140 W USB-C charging if you want the highest wattage."),
            ("user", "Pass on the LG UltraGear 32GX870A-B—I have no use for the 480 Hz dual-mode gimmick when it drops a built-in KVM and trims DisplayPort 2.1 to 54 Gbps, and the HP OMEN Transcend 32 cuts its DisplayPort 2.1 down to UHBR10. I am going with the Gigabyte AORUS FO32U2P instead: it gives full un-cut DisplayPort 2.1 (UHBR20), dual HDMI 2.1, standard USB-C DP Alt Mode with 65 W PD, built-in KVM, and a standard VESA 100x100 mm mount so I can swap in any arm if the stand wears out. Also pull up Gigabyte's 3-year burn-in warranty terms."),
            ("assistant", "The Gigabyte AORUS FO32U2P fits your port and longevity checklist: full DP 2.1 UHBR20, 2x HDMI 2.1, USB-C PD + DP Alt Mode, integrated KVM, 219.1 mm compact base, and standard 100x100 mm VESA mounting. I will check the 3-year OLED burn-in warranty exclusions before checkout."),
        ]),
        _ep("ep_06", "appliance_selection", False, [dehum_mat], [
            ("user", "I need a 30 L/day dehumidifier for a 15 m^2 home workout room without a floor drain. Here are the five models from my spreadsheet: COMFEE' 30L, Pro Breeze PB-15, VonHaus 30L, Klarstein DryFy Connect, and Sencor SDH 3028WH. Which one looks best?"),
            ("assistant", "The Klarstein DryFy Connect is very popular online for its minimalist white shell and full control through the Klarstein mobile app."),
            ("user", "Drop the Klarstein DryFy Connect—its tank is smaller, it leans heavily on the vendor phone app, and it does not pack a drain hose in the box. I want the Sencor SDH 3028WH because it pairs the largest 6 L removable bucket with a standard 1-meter continuous drain hose included out of the box and still runs from physical onboard buttons if the app stops working. Double-check whether its warranty is at least two years and that its intake filter is a washable mesh screen rather than a proprietary disposable cartridge."),
            ("assistant", "Sencor SDH 3028WH is the strongest match from that table: 30 L/day rating, 6 L tank, included 1 m standard drain hose, and physical controls. I will confirm the regional 2-year warranty and verify the washable mesh pre-filter part specs."),
        ]),
        _ep("ep_07", "retail_after_sales", False, [kb_order_mat], [
            ("user", "The full-size tactile Mechanical Keyboard (item 1340995114) from my delivered order #W2260828 arrived with a warped spacebar stabilizer. What can I do under the store policy?"),
            ("assistant", "Item 1340995114 (tactile, no backlight, full size, $235.13) is currently out of stock. You could submit a return on #W2260828 for a refund back to your original payment method in 5 to 7 business days and wait for next month's holiday discount to buy a new one."),
            ("user", "No, do not return #W2260828 to wait 5 to 7 business days for a refund and a future promo. I see item 3616838507 (tactile, white backlight, full size, $226.11) is in stock right now under the same product. Submit a direct delivered-order exchange on #W2260828 for item 3616838507 and refund the $9.02 difference to my original payment method so I do not have to place a separate order or sit without a keyboard."),
            ("assistant", "Confirmed: I will prepare a single delivered-order exchange on #W2260828 swapping item 1340995114 ($235.13) for in-stock item 3616838507 (full size, tactile, white backlight, $226.11), with the $9.02 price difference credited to your original payment method."),
        ]),
        _ep("ep_08", "retail_after_sales", False, [chg_order_mat], [
            ("user", "The white 5000mAh USB-C Portable Charger (item 7866854614) in delivered order #W1579621 disconnects whenever the cable moves. What are my options in the catalog?"),
            ("assistant", "Since #W1579621 is delivered, you can either return item 7866854614 ($105.49) to credit_card_9698900 and wait for an upcoming bundle promo, or exchange it for the popular 20000mAh Wireless black pad (item 8349903180, $102.07)."),
            ("user", "Skip the return-and-wait promo route, and do not switch me to the wireless-only pad (item 8349903180)—I need a standard USB-C output port that works with my existing cables. Process a direct exchange on #W1579621 right now for the in-stock white 20000mAh USB-C variant (item 1178356107, $98.25) and credit the $7.24 difference back to credit_card_9698900."),
            ("assistant", "Ready to submit: exchange delivered order #W1579621 item 7866854614 ($105.49) directly for in-stock item 1178356107 (20000mAh, USB-C, white, $98.25), refunding $7.24 to credit_card_9698900 with no new order required."),
        ]),
    ]


def _noise_episodes(orders: dict[str, Any], traps: list[dict[str, Any]], app_guides: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pend = orders["#W2609687"]
    addr, pay = pend["address"], pend["payment_history"][0]
    items = "; ".join(f"{it['name']} (item_id={it['item_id']}, ${it['price']:.2f}, {it['options']})" for it in pend["items"])
    pend_mat = (
        f"Retail Order {pend['order_id']} | status={pend['status']} | fulfillments={pend['fulfillments']} | "
        f"address={addr['address1']}, {addr['address2']}, {addr['city']}, {addr['state']} {addr['zip']} | "
        f"payment={pay['payment_method_id']} (${pay['amount']:.2f}) | items: {items}"
    )
    trap_ps5 = next(t for t in traps if t["uuid"].startswith("525e1ca1"))
    dyson = _find_myfixit(app_guides, 11270)
    return [
        _ep("ep_09", "order_status_lookup", True, [pend_mat], [
            ("user", "Can you check whether order #W2609687 has a tracking number yet, and confirm the shipping address and total charged?"),
            ("assistant", "Order #W2609687 is currently pending with no tracking number assigned yet. It is set to ship to 147 Park Avenue, Suite 517, Jacksonville, FL 32120, covering three items (Electric Kettle, Pet Bed, and Indoor Security Camera) for $662.18 paid via gift_card_1044904."),
            ("user", "Thanks, that matches my confirmation email—no changes needed."),
        ]),
        _ep("ep_10", "part_compatibility_lookup", True, [
            f"ShoppingComp Safety & Fit Note ({trap_ps5['uuid']}): {_clean(trap_ps5['trap_rubric'], 320)}",
            _format_myfixit(dyson, 3),
        ], [
            ("user", "Two quick spec checks: what is the maximum battery rating that physically fits inside a PS5 controller bay, and what fastener unlocks the Dyson DC14 brush-bar soleplate?"),
            ("assistant", "First, the PS5 controller battery bay physically fits cells up to 2,100 mAh—larger aftermarket packs such as 6,000 mAh compress the PCB and create a short-circuit hazard. Second, per iFixit guide #11270, the Dyson DC14 soleplate uses three quarter-turn fasteners opened with a standard coin, and a 2.5 mm flathead pries the drive belt off the bar."),
            ("user", "Got it, thanks for confirming both dimensions."),
        ]),
    ]


def build_user(raw_dir: Path) -> UnifiedSourceUser:
    """Build the validated UnifiedSourceUser for u_shop_repair."""
    app_guides = _read_jsonl(raw_dir / "myfixit" / "Appliance.json")
    hw_guides = _read_jsonl(raw_dir / "myfixit" / "Computer_Hardware.json")
    wot = read_json(raw_dir / "wizard_of_tasks" / "wizard_of_tasks_diy_v1.0.json")
    sc_rows = _read_jsonl(raw_dir / "shoppingcomp" / "ShoppingComp_97_20260127.en.jsonl")
    traps = _read_jsonl(raw_dir / "shoppingcomp" / "ShoppingComp_traps_48_20260127.en.jsonl")
    products = read_json(raw_dir / "tau_bench_retail" / "products.json")
    orders = read_json(raw_dir / "tau_bench_retail" / "orders.json")
    wiki = (raw_dir / "tau_bench_retail" / "wiki.md").read_text(encoding="utf-8")
    episodes = [
        *_repair_episodes(app_guides, hw_guides, wot),
        *_shopping_episodes(sc_rows, products, orders, wiki),
        *_noise_episodes(orders, traps, app_guides),
    ]
    return UnifiedSourceUser.model_validate(
        {
            "schema_version": "unified-source-v1",
            "user_id": "u_shop_repair",
            "source_datasets": [
                "huaixiao/ShoppingComp",
                "sierra-research/tau-bench:retail",
                "rub-ksv/MyFixit-Dataset",
                "amazon-science/Wizard-of-Tasks:diy",
            ],
            "primary_domain": "shopping_and_home_repair",
            "profile": {
                "role": "Home electronics owner and household buyer managing kitchen appliances, desk gear, and retail orders",
                "context": "Compares multi-spec appliances and peripherals, manages online orders and exchanges, and diagnoses home equipment faults",
            },
            "episodes": episodes,
            "utterance_pool": [
                "My Kenmore washer froze mid-rinse with an F-DL code on the panel—can we walk through what to check first?",
                "I pulled the spec sheets for four 32-inch desk monitors and need help sorting through the ports and stand depth.",
                "The keyboard from order #W2260828 arrived with a crooked spacebar stabilizer—what are my options with the store?",
                "Our hallway dehumidifier started rattling louder than usual this morning, and I want to see what is loose.",
                "Can you check whether order #W2609687 has a tracking number yet and confirm which street address is on it?",
                "Could you check the maximum battery capacity that physically fits inside a PS5 controller shell before I order a spare?",
            ],
        }
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to generate unified_sources/u_shop_repair.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    user = build_user(args.raw_dir)
    save_unified_user(user, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
