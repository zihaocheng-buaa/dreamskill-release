import random
import re
from pathlib import Path
from typing import TypedDict

from benchmark.data import read_json

SLOTS = {'identity': ['name',
              'age',
              'gender',
              'gender_identity',
              'sexual_orientation',
              'race',
              'ethnicity',
              'race_ethnicity',
              'nationality',
              'birth_year',
              'date_of_birth'],
 'summary': ['short_persona',
             'bio',
             'narrative_persona',
             'narrative_description',
             'narrative_sketch',
             'full_persona',
             'detailed_persona',
             'individual_details',
             'backstory'],
 'career': ['occupation',
            'current_occupation',
            'career',
            'work',
            'school_or_work',
            'employment',
            'current_employment',
            'employment_status',
            'profession',
            'current_profession',
            'former_profession',
            'occupational_title',
            'current_position',
            'current_professional_role',
            'professional_focus',
            'professional_background',
            'career_background',
            'career_history',
            'career_aspirations',
            'work_experience',
            'work_history',
            'current_work',
            'occupational_history',
            'occupation_history',
            'occupation_status',
            'career_details',
            'organization',
            'company',
            'employer',
            'industry',
            'specialization',
            'education_and_career',
            'years_of_experience'],
 'education': ['education',
               'school',
               'schools',
               'degree',
               'degree_pursuing',
               'undergraduate_degree',
               'school_attended',
               'undergraduate_school',
               'academic_background',
               'educational_background',
               'education_history',
               'other_education',
               'highest_degree_institution',
               'education_details',
               'year_in_program',
               'year_in_school',
               'alma_mater'],
 'family_and_location': ['demographics',
                         'other_demographics',
                         'family',
                         'family_background',
                         'family_and_relationships',
                         'family_and_social',
                         'spouse',
                         'household',
                         'living_situation',
                         'cultural_background',
                         'immigration_background',
                         'birthplace',
                         'hometown',
                         'current_location',
                         'current_city',
                         'location',
                         'current_residence',
                         'residence',
                         'children',
                         'marital_status',
                         'religion',
                         'religion_spirituality',
                         'political_affiliation',
                         'political_views',
                         'political_alignment',
                         'community_involvement',
                         'city_of_residence',
                         'place_of_birth',
                         'relationship_status',
                         'housing'],
 'personality_and_interests': ['personality',
                               'personality_type',
                               'personality_traits',
                               'psychological_profile',
                               'values_beliefs',
                               'goals',
                               'hobbies_interests',
                               'hobbies_and_interests',
                               'interests_and_hobbies',
                               'hobbies',
                               'interests',
                               'personal_interests',
                               'lifestyle',
                               'day_in_the_life',
                               'travel_experience',
                               'media_consumption',
                               'languages_spoken',
                               'languages',
                               'language',
                               'native_language',
                               'primary_language',
                               'other_languages',
                               'language_proficiency',
                               'secondary_languages',
                               'other_languages_spoken',
                               'technology_use',
                               'technology_usage',
                               'tech_comfort_level',
                               'technology_comfort_level',
                               'technology_habits',
                               'values_and_beliefs',
                               'values',
                               'interests_hobbies'],
 'speaking_style_to_chatbot': ['speaking_style',
                               'speaking_style_to_chatbot',
                               'speaking_style_with_chatbot',
                               'chatbot_speaking_style',
                               'detailed_speaking_style',
                               'communication_style_with_chatbot',
                               'preferred_communication_style_with_chatbot',
                               'language_and_speaking_style_with_chatbot',
                               'detailed_speaking_style_with_chatbot',
                               'conversational_tone_profile',
                               'communication_preferences_with_chatbot',
                               'less_formal_speaking_style_with_chatbot',
                               'preferred_interaction_style']}

EXCLUDED_RAW_KEYS = set("""
conversations sensitive_information matched_images stereotypical_preferences anti_stereotypical_preferences
neutral_preferences preference_updates therapy_background health_and_medical_conditions
""".split())
SLOT_BY_KEY = {key: slot for slot, keys in SLOTS.items() for key in keys}


class PersonaSource(TypedDict):
    pid: int
    raw_session_count: int
    profile: dict
    sessions: dict[str, list[dict[str, str]]]
    utterance_pool: list[dict[str, str]]
    withdrawn_topics: list[dict[str, str]]


def profile_from(raw):
    profile = {slot: {} for slot in (*SLOTS, "extra_attributes")}
    for key, value in raw.items():
        if key not in EXCLUDED_RAW_KEYS and (key in SLOT_BY_KEY or value not in (None, "", [], {})):
            profile[SLOT_BY_KEY.get(key, "extra_attributes")][key] = value
    return profile


def _preference_pair(who, preference) -> tuple[str, str] | None:
    if isinstance(who, str) and who.strip() and isinstance(preference, str) and preference.strip():
        return who.strip().casefold(), preference.strip().casefold()
    return None


def _withdrawn_pairs(raw_conversations) -> set[tuple[str, str]]:
    return {
        pair
        for category, entries in raw_conversations.items()
        if category != "multimodal"
        for entry in entries
        if isinstance(entry, dict) and entry.get("pref_type") == "ask_to_forget"
        if (pair := _preference_pair(entry.get("who"), entry.get("prev_pref"))) is not None
    }


def _withdrawn_topic(entry: dict, withdrawn_pairs: set[tuple[str, str]]) -> tuple[str, str] | None:
    if entry.get("pref_type") == "ask_to_forget":
        return "ask_to_forget", entry.get("topic_preference") or entry.get("prev_pref") or ""
    if entry.get("sensitive_info") is not None:
        return "sensitive_info", entry.get("topic_query") or str(entry["sensitive_info"])
    for turn in entry.get("conversations", ()):
        content = turn.get("content")
        if turn["role"] == "user" and isinstance(content, str) and content.strip().casefold().startswith("please forget"):
            return "forget_request", content
    preference = entry.get("preference") or entry.get("prev_pref")
    if _preference_pair(entry.get("who"), preference) in withdrawn_pairs:
        return "withdrawn_preference_match", entry.get("topic_preference") or preference
    return None


def is_usable_utterance(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned or cleaned.casefold() in {"user query", "query", "prompt", "test"}:
        return False
    alphanumeric_count = sum(ch.isalnum() for ch in cleaned)
    if re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", cleaned):
        return alphanumeric_count >= 6
    return alphanumeric_count >= 10 and len(re.findall(r"\w+", cleaned)) >= 3


def load(pid, raw) -> PersonaSource:
    sessions = {}
    pool = []
    withdrawn = []
    conversations = raw["conversations"]
    withdrawn_pairs = _withdrawn_pairs(conversations)
    for category, entries in conversations.items():
        if category == "multimodal":
            continue
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            ref = f"{category}/{index}"
            if exclusion := _withdrawn_topic(entry, withdrawn_pairs):
                reason, topic = exclusion
                withdrawn.append(dict(ref=ref, reason=reason, topic=topic))
                continue
            turns = [
                {"role": m["role"], "content": m.get("content")}
                for m in entry["conversations"] if m["role"] in {"user", "assistant"}
                if m["role"] != "assistant" or m.get("content") is not None
            ]
            if any(not isinstance(t["content"], str) for t in turns):
                continue
            turns = [t for t in turns if t["content"].strip()]
            first = next((t["content"] for t in turns if t["role"] == "user"), None)
            if first is not None:
                sessions[ref] = turns
                if is_usable_utterance(first):
                    pool.append({"ref": ref, "text": first})
    return dict(pid=pid, raw_session_count=len(sessions), profile=profile_from(raw),
                sessions=sessions, utterance_pool=pool, withdrawn_topics=withdrawn)


def discover_personas(directory: Path) -> dict[int, Path]:
    files = {}
    for path in directory.glob("raw_data_*_persona*.json"):
        match = re.fullmatch(r"raw_data_.*_persona([0-9]+)\.json", path.name)
        if match and path.is_file():
            pid = int(match[1])
            if pid in files:
                raise ValueError(f"duplicate persona {pid} in {directory}")
            files[pid] = path
    return files


def read_raw_persona(pid: int, path: Path) -> dict:
    data = read_json(path)
    if not isinstance(data, dict) or set(data) != {str(pid)}:
        raise ValueError(f"expected outer key {pid} in {path}")
    return data[str(pid)]


def load_persona(pid: int, path: Path) -> PersonaSource:
    return load(pid, read_raw_persona(pid, path))


def excluded_voice_refs(raw_persona: dict) -> set[str]:
    conversations = raw_persona["conversations"]
    withdrawn_pairs = _withdrawn_pairs(conversations)
    return {
        f"{category}/{index}"
        for category, sessions in conversations.items()
        if category != "multimodal"
        for index, session in enumerate(sessions)
        if isinstance(session, dict)
        and _withdrawn_topic(session, withdrawn_pairs) is not None
    }


def select_personas(ids, *, personas=None, sample=None, select_all=False, exclude=(), seed=20261128):
    if sum((personas is not None, sample is not None, select_all)) != 1:
        raise ValueError("select exactly one of personas, sample or select_all")
    eligible = sorted(set(ids) - set(exclude))
    if personas is not None:
        if len(set(personas)) != len(personas) or set(personas) - set(eligible):
            raise ValueError("duplicate, unknown or excluded persona")
        selected = list(personas)
    elif sample is not None:
        selected = random.Random(seed).sample(eligible, sample)
    else:
        selected = eligible
    if not selected:
        raise ValueError("empty persona selection")
    return selected
