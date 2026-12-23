# ==============================================================================
# TOOL: Build & Validate 365-Class Places365 Scene Category Map (P3-05)
# RESPONSIBILITY: Explicit many-to-many mapping for all 365 Places365 labels
# ==============================================================================

import json
import os
import sys

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.core.scene_classifier import load_places365_labels

EXPLICIT_MAPPINGS = {
    # --- Food & Drink ---
    "coffee_shop": {"cafe": 1.0},
    "bakery/shop": {"cafe": 0.65, "restaurant": 0.35},
    "ice_cream_parlor": {"cafe": 0.65, "restaurant": 0.35},
    "restaurant": {"restaurant": 1.0},
    "restaurant_patio": {"restaurant": 0.95, "cafe": 0.3},
    "dining_hall": {"restaurant": 0.9},
    "pizzeria": {"restaurant": 0.95, "fast_food": 0.4},
    "sushi_bar": {"restaurant": 1.0},
    "cafeteria": {"restaurant": 0.85, "fast_food": 0.4},
    "delicatessen": {"restaurant": 0.8, "fast_food": 0.3},
    "diner/outdoor": {"restaurant": 0.9, "fast_food": 0.4},
    "banquet_hall": {"restaurant": 0.85, "hotel_or_resort": 0.35},
    "fastfood_restaurant": {"fast_food": 0.95, "restaurant": 0.55},
    "food_court": {"restaurant": 0.8, "fast_food": 0.6, "market": 0.3},
    "bar": {"restaurant": 0.75, "cafe": 0.3, "entertainment": 0.35},
    "pub/indoor": {"restaurant": 0.75, "entertainment": 0.35},
    "beer_garden": {"restaurant": 0.85, "entertainment": 0.3},
    "beer_hall": {"restaurant": 0.85, "entertainment": 0.3},
    "wet_bar": {"restaurant": 0.6, "hotel_or_resort": 0.3},
    "restaurant_kitchen": {"restaurant": 0.5},

    # --- Lodging (strictly avoid falsely asserting resort from hotel scenes) ---
    "hotel/outdoor": {"hotel_or_resort": 0.9, "hotel": 0.9, "homestay": 0.4, "hostel": 0.4},
    "hotel_room": {"hotel_or_resort": 0.9, "hotel": 0.9, "homestay": 0.45, "hostel": 0.45},
    "inn/outdoor": {"hotel_or_resort": 0.85, "hotel": 0.8, "homestay": 0.6},
    "motel": {"hotel_or_resort": 0.85, "hotel": 0.85, "hostel": 0.4},
    "lobby": {"hotel_or_resort": 0.7, "hotel": 0.7, "cultural_center": 0.25},
    "reception": {"hotel_or_resort": 0.65, "hotel": 0.65},
    "ballroom": {"hotel_or_resort": 0.65, "hotel": 0.6, "cultural_center": 0.35},
    "conference_center": {"hotel_or_resort": 0.5, "cultural_center": 0.55},
    "sauna": {"hotel_or_resort": 0.5, "entertainment": 0.3},
    "jacuzzi/indoor": {"hotel_or_resort": 0.55, "homestay": 0.3},
    "youth_hostel": {"hostel": 0.95, "homestay": 0.5, "hotel_or_resort": 0.4},
    "dorm_room": {"hostel": 0.7, "homestay": 0.35},
    "cottage": {"homestay": 0.85, "hotel_or_resort": 0.45},
    "chalet": {"homestay": 0.85, "hotel_or_resort": 0.5},
    "cabin/outdoor": {"homestay": 0.85, "hotel_or_resort": 0.45, "nature": 0.35},
    "tree_house": {"homestay": 0.7, "nature": 0.5, "attraction": 0.4},
    "hunting_lodge/outdoor": {"homestay": 0.7, "hotel_or_resort": 0.4, "nature": 0.3},
    "beach_house": {"homestay": 0.65, "hotel_or_resort": 0.4, "nature": 0.3},
    "bedroom": {"hotel_or_resort": 0.45, "hotel": 0.45, "homestay": 0.55},
    "bedchamber": {"hotel_or_resort": 0.45, "hotel": 0.45, "homestay": 0.5, "museum": 0.25},

    # --- Religious ---
    "temple/asia": {"religious": 1.0, "landmark": 0.5},
    "pagoda": {"religious": 1.0, "landmark": 0.6},
    "church/indoor": {"religious": 1.0},
    "church/outdoor": {"religious": 1.0, "architecture": 0.5},
    "mosque/outdoor": {"religious": 1.0, "architecture": 0.4},
    "synagogue/outdoor": {"religious": 1.0},
    "mausoleum": {"religious": 0.85, "landmark": 0.7},
    "zen_garden": {"religious": 0.6, "park": 0.55, "attraction": 0.4},

    # --- Museums & Cultural Centers ---
    "museum/indoor": {"museum": 1.0, "cultural_center": 0.4},
    "museum/outdoor": {"museum": 1.0, "landmark": 0.5, "cultural_center": 0.4},
    "natural_history_museum": {"museum": 1.0},
    "science_museum": {"museum": 1.0},
    "art_gallery": {"museum": 0.85, "cultural_center": 0.6},
    "auditorium": {"cultural_center": 0.9, "entertainment": 0.5},
    "amphitheater": {"cultural_center": 0.85, "entertainment": 0.5, "landmark": 0.4},
    "stage/indoor": {"cultural_center": 0.8, "entertainment": 0.6},
    "stage/outdoor": {"cultural_center": 0.75, "entertainment": 0.6},
    "orchestra_pit": {"cultural_center": 0.8, "entertainment": 0.4},

    # --- Markets & Shopping ---
    "bazaar/indoor": {"market": 1.0},
    "bazaar/outdoor": {"market": 1.0},
    "market/indoor": {"market": 1.0},
    "market/outdoor": {"market": 1.0},
    "flea_market/indoor": {"market": 0.95},
    "shopping_mall/indoor": {"market": 0.45, "entertainment": 0.35},
    "department_store": {"market": 0.4},
    "gift_shop": {"market": 0.4, "attraction": 0.2},
    "bookstore": {"cafe": 0.2, "cultural_center": 0.3},
    "supermarket": {"market": 0.45},
    "shopfront": {"market": 0.35, "cafe": 0.2, "restaurant": 0.2},
    "arcade": {"market": 0.35, "architecture": 0.3},

    # --- Entertainment ---
    "movie_theater/indoor": {"entertainment": 1.0},
    "amusement_park": {"entertainment": 1.0, "attraction": 0.6},
    "amusement_arcade": {"entertainment": 0.95},
    "aquarium": {"entertainment": 0.95, "attraction": 0.6},
    "water_park": {"entertainment": 0.95, "attraction": 0.5},
    "bowling_alley": {"entertainment": 0.9},
    "carrousel": {"entertainment": 0.9, "park": 0.3},
    "discotheque": {"entertainment": 0.85, "restaurant": 0.25},
    "ball_pit": {"entertainment": 0.7},
    "stadium/football": {"entertainment": 0.7, "public_space": 0.4},
    "stadium/soccer": {"entertainment": 0.7, "public_space": 0.4},
    "stadium/baseball": {"entertainment": 0.65, "public_space": 0.35},
    "arena/performance": {"entertainment": 0.75, "cultural_center": 0.6},
    "arena/hockey": {"entertainment": 0.65},
    "arena/rodeo": {"entertainment": 0.6},
    "ice_skating_rink/indoor": {"entertainment": 0.75},
    "ice_skating_rink/outdoor": {"entertainment": 0.7},

    # --- Parks & Gardens ---
    "park": {"park": 0.95, "nature": 0.5, "attraction": 0.4},
    "botanical_garden": {"park": 0.95, "nature": 0.7, "attraction": 0.6},
    "formal_garden": {"park": 0.85, "attraction": 0.5, "landmark": 0.3},
    "japanese_garden": {"park": 0.85, "attraction": 0.5, "cafe": 0.2},
    "topiary_garden": {"park": 0.85, "attraction": 0.45},
    "picnic_area": {"park": 0.8, "nature": 0.6},
    "playground": {"park": 0.75, "entertainment": 0.4},
    "gazebo/exterior": {"park": 0.65, "landmark": 0.35, "cafe": 0.2},
    "courtyard": {"architecture": 0.5, "public_space": 0.45, "cafe": 0.25},
    "patio": {"cafe": 0.45, "restaurant": 0.45, "homestay": 0.25},
    "roof_garden": {"cafe": 0.4, "restaurant": 0.35, "park": 0.4},

    # --- Landmarks, Architecture & Public Space ---
    "castle": {"architecture": 0.9, "landmark": 0.85, "attraction": 0.7},
    "palace": {"architecture": 0.9, "landmark": 0.9, "attraction": 0.75},
    "ruin": {"landmark": 0.85, "attraction": 0.7, "architecture": 0.6},
    "arch": {"architecture": 0.85, "landmark": 0.8},
    "bridge": {"landmark": 0.85, "architecture": 0.6, "viewpoint": 0.4},
    "rope_bridge": {"nature": 0.6, "attraction": 0.7, "landmark": 0.4},
    "aqueduct": {"architecture": 0.75, "landmark": 0.7},
    "viaduct": {"architecture": 0.6, "landmark": 0.5},
    "lighthouse": {"architecture": 0.85, "landmark": 0.85, "viewpoint": 0.5},
    "tower": {"architecture": 0.85, "landmark": 0.8, "viewpoint": 0.4},
    "skyscraper": {"architecture": 0.9, "landmark": 0.6},
    "building_facade": {"architecture": 0.7, "landmark": 0.35},
    "kasbah": {"architecture": 0.75, "landmark": 0.7},
    "medina": {"market": 0.5, "architecture": 0.5, "attraction": 0.5},
    "water_tower": {"architecture": 0.4, "landmark": 0.3},
    "windmill": {"architecture": 0.6, "landmark": 0.5, "attraction": 0.4},
    "plaza": {"public_space": 0.9, "landmark": 0.5, "attraction": 0.4},
    "promenade": {"public_space": 0.85, "viewpoint": 0.45, "attraction": 0.4},
    "fountain": {"public_space": 0.75, "landmark": 0.5, "park": 0.4},
    "downtown": {"public_space": 0.6, "landmark": 0.35},
    "street": {"public_space": 0.45},
    "alley": {"public_space": 0.35},
    "boardwalk": {"public_space": 0.6, "nature": 0.45, "viewpoint": 0.4},
    "pier": {"viewpoint": 0.5, "nature": 0.5, "attraction": 0.4},
    "harbor": {"viewpoint": 0.55, "nature": 0.5, "attraction": 0.45},
    "campus": {"cultural_center": 0.4, "public_space": 0.4},
    "archaelogical_excavation": {"landmark": 0.8, "attraction": 0.6},
    "excavation": {"landmark": 0.5, "attraction": 0.3},
    "library/indoor": {"cultural_center": 0.65},
    "library/outdoor": {"cultural_center": 0.6, "architecture": 0.4},
    "pavilion": {"park": 0.5, "architecture": 0.5, "landmark": 0.4},

    # --- Nature, Viewpoints, Beaches & Pools ---
    "waterfall": {"nature": 1.0, "viewpoint": 0.8, "attraction": 0.7},
    "mountain": {"nature": 0.95, "viewpoint": 0.9, "attraction": 0.6},
    "mountain_path": {"nature": 0.95, "viewpoint": 0.8, "attraction": 0.5},
    "mountain_snowy": {"nature": 0.9, "viewpoint": 0.8},
    "canyon": {"nature": 0.95, "viewpoint": 0.85, "attraction": 0.6},
    "cliff": {"nature": 0.95, "viewpoint": 0.85, "attraction": 0.55},
    "badlands": {"nature": 0.9, "viewpoint": 0.75},
    "butte": {"nature": 0.9, "viewpoint": 0.75},
    "volcano": {"nature": 0.95, "viewpoint": 0.85},
    "valley": {"nature": 0.95, "viewpoint": 0.85, "attraction": 0.5},
    "glacier": {"nature": 0.9, "viewpoint": 0.7},
    "grotto": {"nature": 0.95, "attraction": 0.75, "landmark": 0.4},
    "rock_arch": {"nature": 0.95, "viewpoint": 0.8, "landmark": 0.5},
    "rice_paddy": {"nature": 0.95, "viewpoint": 0.85, "attraction": 0.6},
    "rainforest": {"nature": 0.95, "attraction": 0.5},
    "forest/broadleaf": {"nature": 0.95, "park": 0.35},
    "forest_path": {"nature": 0.9, "park": 0.4},
    "forest_road": {"nature": 0.85},
    "lake/natural": {"nature": 0.95, "viewpoint": 0.75, "attraction": 0.55},
    "river": {"nature": 0.9, "viewpoint": 0.65, "attraction": 0.45},
    "creek": {"nature": 0.9, "viewpoint": 0.5},
    "canal/natural": {"nature": 0.8, "market": 0.3, "attraction": 0.4},
    "canal/urban": {"public_space": 0.45, "attraction": 0.4, "market": 0.25},
    "pond": {"nature": 0.8, "park": 0.45},
    "fishpond": {"nature": 0.65, "park": 0.35},
    "swamp": {"nature": 0.85},
    "marsh": {"nature": 0.85},
    "islet": {"nature": 0.95, "viewpoint": 0.8, "landmark": 0.45},
    "coast": {"nature": 0.95, "viewpoint": 0.85, "attraction": 0.55},
    "ocean": {"nature": 0.9, "viewpoint": 0.75},
    "wave": {"nature": 0.8, "viewpoint": 0.5},
    "field/wild": {"nature": 0.85, "viewpoint": 0.5},
    "field/cultivated": {"nature": 0.75, "viewpoint": 0.45},
    "orchard": {"nature": 0.8, "attraction": 0.4},
    "vineyard": {"nature": 0.8, "attraction": 0.4, "restaurant": 0.2},
    "bamboo_forest": {"nature": 0.95, "park": 0.4, "attraction": 0.5},
    "desert/sand": {"nature": 0.9, "viewpoint": 0.7, "attraction": 0.45},
    "desert/vegetation": {"nature": 0.85, "viewpoint": 0.6},
    "hot_spring": {"nature": 0.8, "hotel_or_resort": 0.35, "attraction": 0.55},
    "campsite": {"nature": 0.75, "homestay": 0.45},
    "tree_farm": {"nature": 0.75},
    "tundra": {"nature": 0.8},
    "snowfield": {"nature": 0.8},
    "beach": {"nature": 0.85, "viewpoint": 0.65, "attraction": 0.55, "hotel_or_resort": 0.25},
    "lagoon": {"nature": 0.9, "viewpoint": 0.7, "attraction": 0.5, "hotel_or_resort": 0.25},
    "swimming_pool/outdoor": {"hotel_or_resort": 0.45, "entertainment": 0.45, "nature": 0.2},
    "swimming_pool/indoor": {"hotel_or_resort": 0.45, "entertainment": 0.45},
    "swimming_hole": {"nature": 0.85, "attraction": 0.45},
    "golf_course": {"entertainment": 0.6, "park": 0.4, "hotel_or_resort": 0.3},
    "lawn": {"park": 0.55, "nature": 0.35},
    "village": {"attraction": 0.45, "homestay": 0.35, "nature": 0.3}
}


def main():
    labels_path = os.path.join(root_dir, "weights", "places365", "categories_places365.txt")
    taxonomy_path = os.path.join(root_dir, "configs", "places365", "poi_taxonomy.json")
    out_path = os.path.join(root_dir, "configs", "places365", "scene_category_map.json")

    labels = load_places365_labels(labels_path)
    with open(taxonomy_path, "r", encoding="utf-8") as f:
        tax = json.load(f)
    valid_cats = set()
    for grp_cats in tax["parent_groups"].values():
        valid_cats.update(grp_cats)

    # Ensure every key in EXPLICIT_MAPPINGS actually exists in Places365 labels
    unknown_keys = set(EXPLICIT_MAPPINGS.keys()) - set(labels)
    if unknown_keys:
        raise ValueError(f"Unknown scene keys not in Places365: {sorted(unknown_keys)}")

    scenes_dict = {}
    mapped_count = 0
    for lbl in labels:
        if lbl in EXPLICIT_MAPPINGS:
            targets = EXPLICIT_MAPPINGS[lbl]
            for cat, w in targets.items():
                assert cat in valid_cats, f"Invalid taxonomy category {cat!r} for {lbl!r}"
                assert 0.0 < float(w) <= 1.0, f"Invalid weight {w} for {lbl!r}"
            scenes_dict[lbl] = {"mapped": True, "targets": targets}
            mapped_count += 1
        else:
            scenes_dict[lbl] = {
                "mapped": False,
                "targets": {},
                "reason": "intentionally_unmapped",
            }

    payload = {
        "mapping_version": "places365_to_poi_v2.0",
        "num_total_scenes": len(labels),
        "num_mapped_scenes": mapped_count,
        "num_unmapped_scenes": len(labels) - mapped_count,
        "notes": "Explicit 365/365 mapping; no blind substring matching; lodging scenes do not assert verified resort.",
        "scenes": scenes_dict,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[OK] Built {out_path}: total={len(labels)}, mapped={mapped_count}, unmapped={len(labels) - mapped_count}")


if __name__ == "__main__":
    main()
