# ==============================================================================
# TOOL: Generate Verified P5 Wikimedia Query Plan (Task 1)
# RESPONSIBILITY: Build configs/places365/eval_query_plan.json validated against Catalog V2
# ==============================================================================

import json
import os
import sys

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

LICENSE_WHITELIST = [
    "CC0",
    "Public domain",
    "CC BY 2.0",
    "CC BY 2.5",
    "CC BY 3.0",
    "CC BY 4.0",
    "CC BY-SA 2.0",
    "CC BY-SA 2.5",
    "CC BY-SA 3.0",
    "CC BY-SA 4.0",
]

# (query_id, search_query, group_id, known_poi_id, recognizable, gt_region_override, target_count)
IN_CATALOG_SPECS = [
    # --- North ---
    ("Q_VN_N01", "One Pillar Pagoda Hanoi", "grp_hanoi_mot_cot", "vnp2_181f8901a829c2fa", True, "Hà Nội", 2),
    ("Q_VN_N02", "St Joseph Cathedral Hanoi", "grp_hanoi_st_joseph", "vnp2_1009df8e0ae7e877", True, "Hà Nội", 2),
    ("Q_VN_N03", "Long Bien Bridge Hanoi", "grp_hanoi_long_bien", "vnp2_0923670af6a02a92", True, "Hà Nội", 2),
    ("Q_VN_N04", "Tran Quoc Pagoda Hanoi", "grp_hanoi_tran_quoc", "vnp2_1ac4290e40e7cefe", True, "Hà Nội", 2),
    ("Q_VN_N05", "Hanoi Opera House", "grp_hanoi_opera", "vnp2_560d0796ad938237", True, "Hà Nội", 2),
    ("Q_VN_N06", "Ho Chi Minh Mausoleum Hanoi", "grp_hanoi_mausoleum", "vnp2_a85b589c99b367a7", True, "Hà Nội", 2),
    ("Q_VN_N07", "Temple of Literature Hanoi", "grp_hanoi_van_mieu", "vnp2_c7be5301827f2811", True, "Hà Nội", 2),
    ("Q_VN_N08", "Hoan Kiem Lake Turtle Tower Hanoi", "grp_hanoi_hoan_kiem", "vnp2_e49bd9d1b89a9917", True, "Hà Nội", 2),
    ("Q_VN_N09", "Dong Xuan Market Hanoi", "grp_hanoi_dong_xuan", "vnp2_60e1dcb8c22b097f", True, "Hà Nội", 2),
    ("Q_VN_N10", "Ha Long Bay limestone", "grp_quangninh_halong", "vnp2_febc15d07b0b2f40", True, "Quảng Ninh", 2),
    ("Q_VN_N11", "Tam Coc Ninh Binh", "grp_ninhbinh_tamcoc", "vnp2_35f69ce0f6016af2", True, "Ninh Bình", 2),
    ("Q_VN_N12", "Trang An Ninh Binh", "grp_ninhbinh_trangan", "vnp2_f4d9852dee437c28", True, "Ninh Bình", 2),
    ("Q_VN_N13", "Bai Dinh Pagoda Ninh Binh", "grp_ninhbinh_baidinh", "vnp2_a64525727b6a23bd", True, "Ninh Bình", 2),
    ("Q_VN_N14", "Sa Pa Stone Church", "grp_laocai_sapa_church", "vnp2_06203ed4fb263be2", True, "Lào Cai", 2),
    ("Q_VN_N15", "Fansipan mountain Vietnam", "grp_laocai_fansipan", "vnp2_49db8cf6684e203c", True, "Lào Cai", 2),
    ("Q_VN_N16", "Ban Gioc Waterfall Vietnam", "grp_caobang_bangioc", "vnp2_58e8226603528451", True, "Cao Bằng", 2),
    ("Q_VN_N17", "Ma Pi Leng Pass Ha Giang", "grp_hagiang_mapileng", "vnp2_4dd519f7721727ab", True, "Hà Giang", 2),
    ("Q_VN_N18", "Lung Cu Flag Tower", "grp_hagiang_lungcu", "vnp2_b4bf52693c647e3c", True, "Hà Giang", 2),
    ("Q_VN_N19", "Dien Bien Phu Museum", "grp_dienbien_museum", "vnp2_2abffa701a93adf4", True, "Điện Biên", 2),
    ("Q_VN_N20", "InterContinental Hanoi Landmark72", "grp_hanoi_ic72", "vnp2_42702482574e9ef2", True, "Hà Nội", 2),
    ("Q_VN_N21", "Sheraton Hanoi Hotel", "grp_hanoi_sheraton", "vnp2_22dff1fe0e5faebe", True, "Hà Nội", 2),
    ("Q_VN_N22", "Pho Thin Hanoi", "grp_hanoi_phothin", "vnp2_6011bd4a2addcb26", False, "Hà Nội", 1),
    ("Q_VN_N23", "Ba Be Lake Vietnam", "grp_backan_babe", "vnp2_bdc84e2762910de7", True, "Bắc Kạn", 2),

    # --- Central ---
    ("Q_VN_C01", "Imperial City Hue Vietnam", "grp_hue_imperial", "vnp2_2844b5cedeccf2e1", True, "Thừa Thiên Huế", 2),
    ("Q_VN_C02", "Thien Mu Pagoda Hue", "grp_hue_thienmu", "vnp2_6285938c4314aee8", True, "Thừa Thiên Huế", 2),
    ("Q_VN_C03", "Trang Tien Bridge Hue", "grp_hue_trangtien", "vnp2_88f40d7396b1310b", True, "Thừa Thiên Huế", 2),
    ("Q_VN_C04", "Tomb of Khai Dinh Hue", "grp_hue_khaidinh", "vnp2_90abafd415d20c2c", True, "Thừa Thiên Huế", 2),
    ("Q_VN_C05", "Dragon Bridge Da Nang", "grp_danang_dragon", "vnp2_f572f5fd20d981e1", True, "Đà Nẵng", 2),
    ("Q_VN_C06", "Golden Bridge Ba Na Hills", "grp_danang_goldenbridge", "vnp2_9b9ff09d994d0401", True, "Đà Nẵng", 2),
    ("Q_VN_C07", "Marble Mountains Da Nang", "grp_danang_marblemtn", "vnp2_7707da9b5be561bc", True, "Đà Nẵng", 2),
    ("Q_VN_C08", "Linh Ung Pagoda Son Tra Da Nang", "grp_danang_linhung", "vnp2_d91c8146c0493427", True, "Đà Nẵng", 2),
    ("Q_VN_C09", "Hoi An Ancient Town", "grp_quangnam_hoian", "vnp2_cf28c86ad1badde9", True, "Quảng Nam", 2),
    ("Q_VN_C10", "My Son Sanctuary Vietnam", "grp_quangnam_myson", "vnp2_c343d102a904d8c9", True, "Quảng Nam", 2),
    ("Q_VN_C11", "Po Nagar Cham Towers Nha Trang", "grp_khanhhoa_ponagar", "vnp2_1d9c87e3ca4e21bd", True, "Khánh Hòa", 2),
    ("Q_VN_C12", "Phong Nha Ke Bang", "grp_quangbinh_phongnha", "vnp2_5ae2145b02952d69", True, "Quảng Bình", 2),
    ("Q_VN_C13", "Ganh Da Dia Phu Yen", "grp_phuyen_ganhdadia", "vnp2_c90dfd0b6911a945", True, "Phú Yên", 2),
    ("Q_VN_C14", "Kon Klor communal house", "grp_kontum_konklor", "vnp2_0361ec443c4b9e79", True, "Kon Tum", 2),
    ("Q_VN_C15", "Wooden Church Kon Tum", "grp_kontum_church", "vnp2_869da4ca979f1637", True, "Kon Tum", 2),
    ("Q_VN_C16", "Hon Chong Nha Trang", "grp_khanhhoa_honchong", "vnp2_f0a91d25af3a3d2d", True, "Khánh Hòa", 2),
    ("Q_VN_C17", "Phung Hung Old House Hoi An", "grp_quangnam_phunghung", "vnp2_f3c2da602c387812", True, "Quảng Nam", 1),
    ("Q_VN_C18", "Novotel Nha Trang", "grp_khanhhoa_novotel", "vnp2_5116c4f95df780cf", True, "Khánh Hòa", 1),
    ("Q_VN_C19", "World Coffee Museum Buon Ma Thuot", "grp_daklak_coffeemuseum", "vnp2_25af6c34d11da888", True, "Đắk Lắk", 1),

    # --- South ---
    ("Q_VN_S01", "Independence Palace Ho Chi Minh City", "grp_hcm_dinhdoclap", "vnp2_38f758a5d6d0e66b", True, "TP. Hồ Chí Minh", 2),
    ("Q_VN_S02", "Landmark 81 Ho Chi Minh City", "grp_hcm_landmark81", "vnp2_3ec262e6d7603ef2", True, "TP. Hồ Chí Minh", 2),
    ("Q_VN_S03", "Notre Dame Cathedral Saigon", "grp_hcm_notredame", "vnp2_719cbed8db0c2da8", True, "TP. Hồ Chí Minh", 2),
    ("Q_VN_S04", "Ben Thanh Market Saigon", "grp_hcm_benthanh", "vnp2_7c5e6bf5c01abc51", True, "TP. Hồ Chí Minh", 2),
    ("Q_VN_S05", "Saigon Central Post Office", "grp_hcm_postoffice", "vnp2_9a12f5e1014e5a2d", True, "TP. Hồ Chí Minh", 2),
    ("Q_VN_S06", "Bitexco Financial Tower", "grp_hcm_bitexco", "vnp2_c4a2c069020fe36e", True, "TP. Hồ Chí Minh", 2),
    ("Q_VN_S07", "Nha Rong Wharf Ho Chi Minh City", "grp_hcm_nharong", "vnp2_aaa150e5c56134d0", True, "TP. Hồ Chí Minh", 2),
    ("Q_VN_S08", "Nguyen Hue Walking Street", "grp_hcm_nguyenhue", "vnp2_752aaaf0c74810fe", True, "TP. Hồ Chí Minh", 2),
    ("Q_VN_S09", "Xuan Huong Lake Da Lat", "grp_lamdong_xuanhuong", "vnp2_874631824704e155", True, "Lâm Đồng", 2),
    ("Q_VN_S10", "Da Lat Market", "grp_lamdong_dalatmarket", "vnp2_f7a0490f209c468d", True, "Lâm Đồng", 2),
    ("Q_VN_S11", "Cai Rang Floating Market Can Tho", "grp_cantho_cairang", "vnp2_8e419efe39be9fd1", True, "Cần Thơ", 2),
    ("Q_VN_S12", "Ninh Kieu Wharf Can Tho", "grp_cantho_ninhkieu", "vnp2_dfdfff32a25c0158", True, "Cần Thơ", 2),
    ("Q_VN_S13", "Christ of Vung Tau", "grp_brvt_christ", "vnp2_78a25d898041ac50", True, "Bà Rịa - Vũng Tàu", 2),
    ("Q_VN_S14", "Ke Ga Lighthouse", "grp_binhthuan_kega", "vnp2_31bf80df412652c3", True, "Bình Thuận", 2),
    ("Q_VN_S15", "Mui Ne sand dunes", "grp_binhthuan_muine", "vnp2_746af7ec2e34b514", True, "Bình Thuận", 2),
    ("Q_VN_S16", "Tra Su Cajuput Forest", "grp_angiang_trasu", "vnp2_9ed2e9edcd629caf", True, "An Giang", 2),
    ("Q_VN_S17", '"Highlands Coffee"', "grp_brand_highlands_hanoi", "vnp2_01f250e2fc78dbe4", False, "Hà Nội", 2),
    ("Q_VN_S18", '"Cong Caphe" OR "Cộng Cà Phê"', "grp_brand_congcaphe_hcm", "vnp2_03af0e2ebd169f10", False, "TP. Hồ Chí Minh", 2),
    ("Q_VN_S19", '"Starbucks" "Ho Chi Minh"', "grp_brand_starbucks_hcm", "vnp2_01f09cc25c800fee", False, "TP. Hồ Chí Minh", 2),
    ("Q_VN_S20", '"Phuc Long" coffee', "grp_brand_phuclong_hcm", "vnp2_19f8f3c48efead33", False, "TP. Hồ Chí Minh", 2),
    ("Q_VN_S21", '"The Coffee House" Vietnam', "grp_brand_tch_hanoi", "vnp2_054fea0ddaf5eabb", False, "Hà Nội", 2),
    ("Q_VN_S22", "JW Marriott Phu Quoc", "grp_kiengiang_marriott", "vnp2_852ddf5b8d2557d2", True, "Kiên Giang", 2),
]

# (query_id, search_query, group_id, catalog_membership, gt_category, gt_region, target_count)
AMBIGUOUS_SPECS = [
    ("Q_AMB_CAFE_01", '"coffee shop" interior', "grp_amb_cafe_01", "ambiguous", "cafe", "UNRESOLVED", 4),
    ("Q_AMB_CAFE_02", '"cafe interior"', "grp_amb_cafe_02", "ambiguous", "cafe", "UNRESOLVED", 4),
    ("Q_AMB_CAFE_03", '"sidewalk cafe" OR "outdoor cafe"', "grp_amb_cafe_03", "ambiguous", "cafe", "UNRESOLVED", 4),
    ("Q_AMB_CAFE_04", '"Vietnamese coffee" cafe', "grp_amb_cafe_04", "ambiguous", "cafe", "UNRESOLVED", 4),
    ("Q_AMB_CAFE_05", '"coffeehouse" interior', "grp_amb_cafe_05", "ambiguous", "cafe", "UNRESOLVED", 4),
    ("Q_AMB_CAFE_06", '"espresso bar"', "grp_amb_cafe_06", "ambiguous", "cafe", "UNRESOLVED", 4),
    ("Q_AMB_REST_01", "Vietnamese restaurant interior", "grp_amb_rest_01", "ambiguous", "restaurant", "UNRESOLVED", 4),
    ("Q_AMB_REST_02", "restaurant dining room tables", "grp_amb_rest_02", "ambiguous", "restaurant", "UNRESOLVED", 4),
    ("Q_AMB_REST_03", "Asian street food restaurant", "grp_amb_rest_03", "ambiguous", "restaurant", "UNRESOLVED", 4),
    ("Q_AMB_REST_04", "seafood restaurant dining", "grp_amb_rest_04", "ambiguous", "restaurant", "UNRESOLVED", 4),
    ("Q_AMB_REST_05", "bistro restaurant patio", "grp_amb_rest_05", "ambiguous", "restaurant", "UNRESOLVED", 4),
    ("Q_AMB_HOT_01", "hotel room bed interior", "grp_amb_hotel_01", "ambiguous", "hotel_or_resort", "UNRESOLVED", 4),
    ("Q_AMB_HOT_02", "hotel lobby reception interior", "grp_amb_hotel_02", "ambiguous", "hotel_or_resort", "UNRESOLVED", 4),
    ("Q_AMB_HOT_03", "luxury hotel swimming pool", "grp_amb_hotel_03", "ambiguous", "hotel_or_resort", "UNRESOLVED", 4),
    ("Q_AMB_HOT_04", "wooden bungalow homestay garden", "grp_amb_homestay_01", "ambiguous", "homestay", "UNRESOLVED", 4),
    ("Q_AMB_HOT_05", "guesthouse bedroom interior", "grp_amb_homestay_02", "ambiguous", "homestay", "UNRESOLVED", 4),
    ("Q_AMB_NAT_01", "Vietnam terraced rice fields", "grp_amb_nature_01", "ambiguous", "nature", "Lào Cai", 3),
    ("Q_AMB_NAT_02", "tropical sandy beach Vietnam", "grp_amb_nature_02", "ambiguous", "nature", "UNRESOLVED", 3),
    ("Q_AMB_MKT_01", "Vietnam wet market vendors", "grp_amb_market_01", "ambiguous", "market", "UNRESOLVED", 3),
    ("Q_AMB_PRK_01", "city public park trees pathway", "grp_amb_park_01", "ambiguous", "park", "UNRESOLVED", 3),
    ("Q_AMB_REL_01", "Buddhist pagoda courtyard Vietnam", "grp_amb_rel_01", "ambiguous", "religious", "UNRESOLVED", 3),
]

OOD_FOREIGN_SPECS = [
    ("Q_FOR_01", "Eiffel Tower Paris France", "grp_for_eiffel", "out_of_catalog_foreign", "ood", "UNRESOLVED", 2),
    ("Q_FOR_02", "Mount Fuji Japan", "grp_for_fuji", "out_of_catalog_foreign", "ood", "UNRESOLVED", 2),
    ("Q_FOR_03", "Angkor Wat Cambodia", "grp_for_angkor", "out_of_catalog_foreign", "ood", "UNRESOLVED", 2),
    ("Q_FOR_04", "Sydney Opera House Australia", "grp_for_sydney", "out_of_catalog_foreign", "ood", "UNRESOLVED", 2),
    ("Q_FOR_05", "Colosseum Rome Italy", "grp_for_colosseum", "out_of_catalog_foreign", "ood", "UNRESOLVED", 2),
    ("Q_FOR_06", "Taj Mahal Agra India", "grp_for_tajmahal", "out_of_catalog_foreign", "ood", "UNRESOLVED", 2),
    ("Q_FOR_07", "Golden Gate Bridge San Francisco", "grp_for_goldengate", "out_of_catalog_foreign", "ood", "UNRESOLVED", 2),
    ("Q_FOR_08", "Big Ben Elizabeth Tower London", "grp_for_bigben", "out_of_catalog_foreign", "ood", "UNRESOLVED", 2),
    ("Q_FOR_09", "Kinkaku-ji Kyoto Japan", "grp_for_kinkakuji", "out_of_catalog_foreign", "ood", "UNRESOLVED", 2),
    ("Q_FOR_10", "Petronas Twin Towers Kuala Lumpur", "grp_for_petronas", "out_of_catalog_foreign", "ood", "UNRESOLVED", 2),
    ("Q_FOR_11", "Marina Bay Sands Singapore", "grp_for_marinabay", "out_of_catalog_foreign", "ood", "UNRESOLVED", 2),
    ("Q_FOR_12", "Wat Arun Bangkok Thailand", "grp_for_watarun", "out_of_catalog_foreign", "ood", "UNRESOLVED", 2),
    ("Q_FOR_13", "Statue of Liberty New York", "grp_for_liberty", "out_of_catalog_foreign", "ood", "UNRESOLVED", 2),
    ("Q_FOR_14", "Machu Picchu Peru", "grp_for_machupicchu", "out_of_catalog_foreign", "ood", "UNRESOLVED", 2),
]

OOD_NONPLACE_SPECS = [
    ("Q_OOD_01", "Pho Vietnamese noodle soup bowl", "grp_ood_pho", "non_place_ood", "ood", "UNRESOLVED", 3),
    ("Q_OOD_02", "Banh mi Vietnamese sandwich", "grp_ood_banhmi", "non_place_ood", "ood", "UNRESOLVED", 2),
    ("Q_OOD_03", "Latte art coffee cup closeup", "grp_ood_coffee_cup", "non_place_ood", "ood", "UNRESOLVED", 3),
    ("Q_OOD_04", "Golden Retriever dog portrait", "grp_ood_dog", "non_place_ood", "ood", "UNRESOLVED", 3),
    ("Q_OOD_05", "Domestic cat closeup portrait", "grp_ood_cat", "non_place_ood", "ood", "UNRESOLVED", 3),
    ("Q_OOD_06", "Laptop keyboard desk closeup", "grp_ood_laptop", "non_place_ood", "ood", "UNRESOLVED", 3),
    ("Q_OOD_07", "Pizza slice plate closeup", "grp_ood_pizza", "non_place_ood", "ood", "UNRESOLVED", 2),
    ("Q_OOD_08", "Mango tropical fruit closeup", "grp_ood_fruit", "non_place_ood", "ood", "UNRESOLVED", 3),
    ("Q_OOD_09", "Wristwatch macro closeup", "grp_ood_watch", "non_place_ood", "ood", "UNRESOLVED", 2),
    ("Q_OOD_10", "Running shoe sneaker product", "grp_ood_shoe", "non_place_ood", "ood", "UNRESOLVED", 2),
    ("Q_OOD_11", "Smartphone screen hand holding", "grp_ood_phone", "non_place_ood", "ood", "UNRESOLVED", 2),
    ("Q_OOD_12", "Soccer ball on grass closeup", "grp_ood_ball", "non_place_ood", "ood", "UNRESOLVED", 2),
]


def main():
    catalog_path = os.path.join(root_dir, "data", "poi_v2", "v2_8a77f63ed007", "catalog.jsonl")
    with open(catalog_path, "r", encoding="utf-8") as f:
        by_id = {}
        for line in f:
            if line.strip():
                r = json.loads(line)
                by_id[r["poi_id"]] = r

    queries = []
    for qid, sq, gid, pid, recog, region_ovr, cnt in IN_CATALOG_SPECS:
        if pid not in by_id:
            raise KeyError(f"Invalid known_poi_id in IN_CATALOG_SPECS: {pid} ({qid})")
        rec = by_id[pid]
        queries.append({
            "query_id": qid,
            "search_query": sq,
            "group_id": gid,
            "preferred_split": "auto",
            "catalog_membership": "in_catalog",
            "known_poi_id": pid,
            "poi_name_ref": rec["name"],
            "recognizable": bool(recog),
            "gt_category": rec["category"],
            "gt_region": rec["province"] or region_ovr or "UNRESOLVED",
            "gt_lat": rec["lat"],
            "gt_lon": rec["lon"],
            "target_count": cnt,
        })

    for spec_list in (AMBIGUOUS_SPECS, OOD_FOREIGN_SPECS, OOD_NONPLACE_SPECS):
        for qid, sq, gid, mem, cat, reg, cnt in spec_list:
            queries.append({
                "query_id": qid,
                "search_query": sq,
                "group_id": gid,
                "preferred_split": "auto",
                "catalog_membership": mem,
                "known_poi_id": "",
                "poi_name_ref": "",
                "recognizable": False,
                "gt_category": cat,
                "gt_region": reg,
                "gt_lat": "",
                "gt_lon": "",
                "target_count": cnt,
            })

    out_path = os.path.join(root_dir, "configs", "places365", "eval_query_plan.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "plan_version": "p5_wikimedia_plan_v1.0",
            "license_whitelist": LICENSE_WHITELIST,
            "queries": queries,
        }, f, ensure_ascii=False, indent=2)

    print(f"[OK] Generated {out_path} with {len(queries)} queries (total target={sum(q['target_count'] for q in queries)})")


if __name__ == "__main__":
    main()
