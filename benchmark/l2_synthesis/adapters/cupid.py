"""Build L2 profiles from CUPID contrastive histories and intact cross-domain activities.

CUPID, Kim et al. (2025), CC BY 4.0, https://huggingface.co/datasets/kixlab/CUPID.
Only the source person's previous dialogues are imported. The extra activities
are synthetic combinations, not part of the original CUPID person's history.
"""

import argparse
from pathlib import Path

from benchmark.data import read_json, require

from ..unified_source import SourceEpisode, UnifiedSourceUser, save_unified_user
from .cross_domain import Activity, _compose, _load_activities


ACTIVITIES = (
    ("1+creative_writer", "literature", (3, 4, 7, 8), "books",
     "Presents literary criticism to reading societies."),
    ("8+student_and_beginning_guitarist", "guitar", (1, 4, 5, 7), "music",
     "Practices guitar with local music groups."),
    ("10+marketing_executive_and_tv_show_enthusiast", "recaps", (1, 3, 5, 6), "media",
     "Writes episode recaps and fan analyses for a television series."),
    ("11+amateur_meteorologist", "weather", (1, 2, 3, 5), "community",
     "Contributes weather reports to regional networks."),
    ("12+high_school_civics_teacher", "civics", (2, 3, 4, 5), "school",
     "Prepares civics presentations for high school classes."),
    ("23+nature_conservationist", "trails", (5, 6, 7, 8), "community",
     "Helps a local group plan and present wetland restoration projects."),
    ("29+choir_conductor", "choir", (3, 4, 7, 8), "music",
     "Leads rehearsals for a community choir."),
    ("30+pta_president", "pta", (2, 3, 5, 8), "school",
     "Prepares open houses and parent association meetings."),
    ("37+retired_sports_commentator", "broadcasts", (3, 4, 5, 7), "media",
     "Produces short features on the history of sports broadcasting."),
    ("40+it_project_manager", "web", (1, 2, 3, 8), "technology",
     "Plans website projects with external clients."),
    ("43+jazz_musician_and_bandleader", "live_music", (2, 4, 7, 8), "music",
     "Plans rehearsals and performances for a jazz band."),
    ("50+urban_planning_consultant", "development", (1, 3, 6, 8), "community",
     "Presents rural development projects to community and professional audiences."),
    ("55+fantasy_novelist", "novel", (2, 4, 5, 8), "books",
     "Works on a fantasy novel in regular writing sessions."),
    ("61+sports_analyst", "athletics", (1, 3, 4, 6), "sports",
     "Prepares reports on training data for athletics clubs."),
    ("67+ornithologist", "birding", (1, 2, 3, 5), "nature",
     "Participates in bird observation surveys."),
    ("68+cultural_tourism_developer", "festivals", (1, 2, 4, 8), "community",
     "Helps organize seasonal heritage events."),
    ("73+singer-songwriter", "sampling", (2, 3, 6, 8), "music",
     "Selects and mixes samples for home music recordings."),
    ("81+university_administrator", "committee", (1, 3, 6, 7), "school",
     "Prepares materials for university committees."),
    ("82+antique_collector", "antiques", (1, 2, 3, 5), "heritage",
     "Collects and researches film memorabilia."),
    ("87+senior_radio_archivist", "recordings", (2, 5, 6, 7), "heritage",
     "Helps preserve historical audio recordings."),
    ("93+camera_equipment_reviewer", "lenses", (1, 3, 6, 7), "media",
     "Scripts camera equipment explainers for social media."),
    ("98+historical_preservationist", "archive_tours", (3, 4, 6, 7), "heritage",
     "Plans tours and writes guides for a film archive."),
    ("103+professional_genealogist", "genealogy", (2, 3, 5, 7), "heritage",
     "Writes about family history for genealogy groups."),
    ("105+commuter_and_junior_accountant", "transit", (1, 5, 6, 7), "community",
     "Coordinates a carpool and plans a daily commute."),
    ("119+cartographer", "terrain", (2, 3, 4, 6), "mapping",
     "Documents terrain analysis and mapping projects."),
    ("121+travel_blogger", "crafts", (1, 2, 3, 5), "arts",
     "Covers craft traditions and makers for local publications."),
    ("122+musician_and_guitarist", "gigs", (1, 3, 4, 6), "music",
     "Plays guitar on stage and in the studio."),
    ("128+music_producer", "studio", (1, 3, 4, 8), "music",
     "Coordinates recording sessions with musicians."),
    ("135+business_strategist", "markets", (1, 2, 3, 8), "business",
     "Compares operational data across regional markets."),
    ("141+film_festival_programmer", "promotion", (1, 3, 6, 7), "media",
     "Publicizes festival film screenings."),
    ("142+sports_events_coordinator", "inspections", (1, 3, 4, 8), "sports",
     "Coordinates equipment checks at sporting venues."),
    ("143+orchestra_conductor", "concerts", (1, 2, 6, 8), "music",
     "Plans concert programs and music workshops."),
    ("150+marketing_research_analyst", "jazz", (1, 4, 6, 7), "arts",
     "Writes about local jazz venues and performances."),
    ("155+environmental_advocate", "restoration", (1, 2, 3, 5), "community",
     "Prepares materials for rural environmental projects."),
    ("159+language_educator", "teaching", (2, 3, 5, 6), "school",
     "Shares language teaching projects with other educators."),
    ("164+urban_planner", "city", (1, 2, 6, 7), "community",
     "Writes updates for residents on city planning projects."),
    ("168+photographer", "editing", (4, 5, 6, 8), "photography",
     "Develops and edits photographs using desktop software."),
    ("169+novelist", "historical_fiction", (2, 4, 6, 7), "books",
     "Writes and presents historical fiction."),
    ("171+amateur_astronomer", "stargazing", (1, 2, 7, 8), "nature",
     "Plans amateur astronomy observations."),
    ("173+event_organizer", "booking", (1, 3, 4, 5), "events",
     "Arranges bookings with entertainment agencies."),
    ("187+record_producer", "audio", (2, 3, 6, 7), "music",
     "Produces and edits music in digital recording software."),
    ("196+stamp_collector", "stamps", (1, 2, 3, 7), "heritage",
     "Collects and authenticates rare postage stamps."),
    ("198+theological_seminary_librarian", "manuscripts", (2, 3, 5, 6), "heritage",
     "Helps review and document manuscript collections."),
    ("213+marketing_executive", "testing", (1, 4, 5, 6), "business",
     "Plans and analyzes marketing campaign tests."),
    ("224+amateur_traveler_and_nature_enthusiast", "field_photos", (1, 2, 3, 5), "photography",
     "Plans nature photography outings."),
    ("229+guitarist", "rehearsals", (1, 4, 6, 7), "music",
     "Plays guitar in a band and helps plan rehearsals."),
    ("232+photographer", "portfolio", (1, 3, 4, 8), "photography",
     "Maintains an art and commercial photography portfolio."),
    ("241+television_archivist", "television", (1, 2, 3, 5), "heritage",
     "Researches past television productions in archives."),
    ("246+senior_manuscript_curator", "reading_rooms", (1, 3, 5, 7), "heritage",
     "Organizes workspace for manuscript collections and visiting readers."),
)


PROFILES = {
    "193+research_mathematician": ("rebuttal", "math", "shopping"),
    "183+communications_skills_trainer": ("scheduling", "writing", "returns"),
    "88+data_scientist": ("papers", "retrospectives", "repair"),
    "89+game_designer": ("scheduling", "retrospectives", "shopping"),
    "120+education_consultant": ("math", "writing", "correspondence"),
    "0+television_producer": ("scheduling", "television", "studio"),
    "2+sports_journalist": ("shopping", "broadcasts", "inspections"),
    "3+television_scriptwriter": ("writing", "antiques", "novel"),
    "7+food_critic": ("returns", "crafts", "festivals"),
    "25+music_curator": ("shopping", "live_music", "recordings"),
    "27+film_festival_programmer": ("correspondence", "booking", "antiques"),
    "59+literary_festival_director": ("scheduling", "literature", "promotion"),
    "115+science_fiction_writer": ("repair", "archive_tours", "stargazing"),
    "189+acquisitions_editor": ("writing", "manuscripts", "historical_fiction"),
    "182+travel_blogger": ("shopping", "field_photos", "trails"),
    "215+film_critic": ("repair", "recaps", "television"),
    "250+video_game_reviewer": ("retrospectives", "lenses", "audio"),
    "14+high_school_music_teacher": ("math", "guitar", "pta"),
    "166+high_school_teacher": ("writing", "literature", "guitar"),
    "45+school_administrator": ("correspondence", "pta", "city"),
    "76+high_school_physics_teacher": ("math", "stargazing", "weather"),
    "79+mathematics_professor": ("math", "committee", "stamps"),
    "84+youth_services_librarian": ("returns", "reading_rooms", "recaps"),
    "157+music_education_specialist": ("scheduling", "choir", "audio"),
    "209+high_school_geography_teacher": ("writing", "terrain", "birding"),
    "165+gender_equality_consultant": ("scheduling", "pta", "recaps"),
    "252+visual_arts_educator": ("repair", "editing", "crafts"),
    "95+high_school_history_teacher": ("math", "civics", "historical_fiction"),
    "5+gis_specialist": ("papers", "development", "birding"),
    "57+astronomer": ("rebuttal", "field_photos", "committee"),
    "218+astrophysicist": ("papers", "audio", "stargazing"),
    "90+data_analyst": ("retrospectives", "testing", "transit"),
    "167+geographer": ("math", "weather", "restoration"),
    "136+agricultural_economist": ("correspondence", "markets", "development"),
    "100+linguistics_professor": ("writing", "committee", "literature"),
    "221+planetary_geologist": ("rebuttal", "terrain", "field_photos"),
    "75+science_editor": ("returns", "birding", "manuscripts"),
    "202+nba_analyst_and_statistician": ("shopping", "broadcasts", "athletics"),
    "190+sports_analytics_consultant": ("papers", "inspections", "testing"),
    "34+game_developer": ("retrospectives", "web", "rehearsals"),
    "148+real_estate_developer": ("correspondence", "concerts", "city"),
    "4+interior_designer": ("shopping", "reading_rooms", "portfolio"),
    "28+events_coordinator": ("scheduling", "inspections", "promotion"),
    "154+retail_strategy_consultant": ("correspondence", "markets", "web"),
    "176+startup_advisor": ("correspondence", "testing", "editing"),
    "207+mobile_device_reviewer": ("returns", "sampling", "editing"),
    "63+real_estate_investor": ("repair", "development", "transit"),
    "99+food_import_entrepreneur": ("returns", "markets", "festivals"),
    "156+international_relations_data_analyst": ("scheduling", "city", "weather"),
    "106+marketing_specialist": ("shopping", "portfolio", "promotion"),
    "203+fashion_designer": ("repair", "crafts", "lenses"),
    "20+art_curator": ("writing", "festivals", "reading_rooms"),
    "101+research_linguist": ("papers", "teaching", "genealogy"),
    "83+media_researcher": ("retrospectives", "television", "jazz"),
    "60+sociologist": ("scheduling", "restoration", "genealogy"),
    "113+demographer": ("math", "terrain", "trails"),
    "47+cultural_anthropologist": ("returns", "historical_fiction", "stamps"),
    "226+musicologist": ("repair", "recordings", "gigs"),
    "201+historical_archivist": ("shopping", "manuscripts", "genealogy"),
    "85+design_research_associate": ("retrospectives", "web", "portfolio"),
}


def _read_histories(cupid_dir: Path):
    wanted = PROFILES.keys() | {person for person, *_ in ACTIVITIES}
    rows, selected_indices = {}, set()
    for path in sorted(cupid_dir.glob("rows-*.json")):
        for entry in read_json(path)["rows"]:
            row = entry["row"]
            person = row["persona_id"]
            if row["instance_type"] != "contrastive" or person not in wanted:
                continue
            number = entry["row_idx"]
            require(type(number) is int and number >= 0 and entry["truncated_cells"] == [],
                    f"{path}: incomplete CUPID row {number}")
            require(person not in rows and number not in selected_indices, f"{person}: duplicate CUPID history")
            prior = row["prior_interactions"]
            require(isinstance(prior, list) and len(prior) == 8,
                    f"{person}: expected all eight CUPID history sessions")
            selected_indices.add(number)
            rows[person] = number, prior
    missing = wanted - rows.keys()
    require(not missing, f"{cupid_dir}: missing CUPID histories for {sorted(missing)}")
    return rows


def _activity(row, indices, domain, name, context):
    number, prior = row
    episodes = [
        SourceEpisode(ref=f"{domain}__{number}:{i}", domain_hint=name, messages=prior[i - 1]["dialogue"])
        for i in indices
    ]
    requests = tuple(next(m.content for m in e.messages if m.role == "user") for e in episodes) if context else ()
    return Activity(domain, indices, ("kixlab/CUPID",), context, requests), episodes


def _remove_office_references(histories):
    """Exclude the older adapter's CUPID excerpts, including a benchmark request."""
    for name, (activity, episodes) in histories.items():
        if activity.domain != "office":
            continue
        datasets = tuple(d for d in activity.datasets if d not in {"kixlab/CUPID", "kixlab/CUPID-Raw"})
        cleaned = [
            e.model_copy(update={"materials": [m for m in e.materials if not m.startswith("CUPID ")]})
            for e in episodes
        ]
        histories[name] = activity._replace(datasets=datasets), cleaned


def build_users(raw_sources_dir: Path, cupid_dir: Path) -> list[UnifiedSourceUser]:
    rows = _read_histories(cupid_dir)
    histories, _ = _load_activities(raw_sources_dir)
    _remove_office_references(histories)
    for person, name, indices, domain, context in ACTIVITIES:
        histories[name] = _activity(rows[person], indices, f"cupid_{domain}", name, context)
    users = []
    for person, names in PROFILES.items():
        occupation = person.partition("+")[2]
        uid = "cupid_" + person.replace("+", "_")
        histories[person] = _activity(rows[person], tuple(range(1, 9)), "cupid", occupation, "")
        users.append(_compose(histories, None, uid, occupation.replace("_", " "), (person, *names), occupation))
    return users


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-sources-dir", type=Path, required=True)
    parser.add_argument("--cupid-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    for user in build_users(args.raw_sources_dir, args.cupid_dir):
        save_unified_user(user, args.output_dir / f"{user.user_id}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
