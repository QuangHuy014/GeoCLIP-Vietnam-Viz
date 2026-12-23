# ==============================================================================
# MODULE: Map Builder & Visualization (Frontend UI Team: Dev 3)
# RESPONSIBILITY: Generate Folium / Leaflet interactive map with custom markers
# ==============================================================================

import folium
import html
from typing import List, Dict, Tuple, Optional
from src.gis.distance_metrics import haversine_distance

def create_prediction_map(predictions: List[Dict],
                          map_center: List[float] = None,
                          zoom_start: int = 6,
                          ground_truth: Tuple[float, float] = None,
                          save_html_path: str = None) -> folium.Map:
    """
    Tạo bản đồ tương tác Folium hiển thị Top-K kết quả dự đoán địa danh Việt Nam.
    Args:
        predictions: Danh sách kết quả từ GeoCLIPService.predict()
        map_center: [Lat, Lon] trung tâm bản đồ (Mặc định: Đà Nẵng [16.047, 108.206])
        zoom_start: Mức phóng to ban đầu (mặc định = 6 để thấy toàn cảnh Việt Nam)
        ground_truth: (Lat, Lon) tọa độ thực tế nếu có để đo khoảng cách và vẽ đường nối
        save_html_path: Đường dẫn lưu file HTML nếu muốn xuất file
    Returns:
        Đối tượng folium.Map
    """
    if map_center is None:
        if ground_truth:
            map_center = [ground_truth[0], ground_truth[1]]
            zoom_start = 12
        elif predictions and len(predictions) > 0:
            map_center = [predictions[0]['lat'], predictions[0]['lon']]
            zoom_start = 12
        else:
            map_center = [16.047079, 108.206230]
            zoom_start = 6

    m = folium.Map(
        location=map_center,
        zoom_start=zoom_start,
        tiles="OpenStreetMap",
        control_scale=True
    )

    # Nếu có tọa độ thực tế (Ground Truth), vẽ điểm xanh lá cây
    if ground_truth:
        gt_lat, gt_lon = ground_truth
        folium.Marker(
            location=[gt_lat, gt_lon],
            popup=folium.Popup(f"<b>🎯 VỊ TRÍ THỰC TẾ (Ground Truth)</b><br>Lat: {gt_lat:.6f}, Lon: {gt_lon:.6f}", max_width=250),
            tooltip="🎯 Vị trí thực tế",
            icon=folium.Icon(color='green', icon='ok-sign', prefix='glyphicon')
        ).add_to(m)

        # Vẽ đường Geodesic nối từ Tọa độ thật -> Top 1 Dự đoán
        if predictions and len(predictions) > 0:
            pred_lat, pred_lon = predictions[0]['lat'], predictions[0]['lon']
            folium.PolyLine(
                locations=[[gt_lat, gt_lon], [pred_lat, pred_lon]],
                color="#E53E3E",
                weight=3,
                dash_array="8, 8",
                tooltip="Đường sai số Geodesic (Khoảng cách đường chim bay)"
            ).add_to(m)

    # Thêm các điểm ghim dự đoán (Markers)
    for p in predictions:
        rank = p.get('rank', 1)
        lat = p['lat']
        lon = p['lon']
        name = p.get('name', 'Địa điểm')
        category = p.get('category', 'Danh lam')
        province = p.get('province', 'Việt Nam')
        prob = p.get('prob_percent', 0.0)
        gmaps_url = p.get('gmaps_url', f"https://www.google.com/maps?q={lat},{lon}")

        # Định dạng Popup HTML chuyên nghiệp
        popup_html = f"""
        <div style="font-family: Arial, sans-serif; width: 220px; font-size: 13px;">
            <div style="background-color: {'#E53E3E' if rank == 1 else '#3182CE'}; color: white; padding: 6px; border-radius: 4px; font-weight: bold; text-align: center;">
                {'⭐ HẠNG 1' if rank == 1 else f'HẠNG #{rank}'} ({prob:.2f}%)
            </div>
            <div style="padding: 8px 4px;">
                <h4 style="margin: 4px 0; color: #2D3748;">{name}</h4>
                <p style="margin: 2px 0; color: #718096;"><b>Tỉnh/Thành:</b> {province}</p>
                <p style="margin: 2px 0; color: #718096;"><b>Loại hình:</b> {category}</p>
                <p style="margin: 2px 0; font-size: 11px; color: #A0AEC0;">Tọa độ: {lat:.4f}, {lon:.4f}</p>
                <div style="margin-top: 8px; text-align: center;">
                    <a href="{gmaps_url}" target="_blank" style="background-color: #38A169; color: white; padding: 4px 10px; border-radius: 4px; text-decoration: none; font-size: 12px; display: inline-block;">
                        📍 Xem trên Google Maps
                    </a>
                </div>
            </div>
        </div>
        """

        # Chọn màu sắc và biểu tượng theo thứ hạng
        if rank == 1:
            icon_color = 'red'
            icon_name = 'star'
        elif rank == 2:
            icon_color = 'orange'
            icon_name = 'info-sign'
        else:
            icon_color = 'blue'
            icon_name = 'map-marker'

        folium.Marker(
            location=[lat, lon],
            popup=folium.Popup(popup_html, max_width=300),
            tooltip=f"Hạng #{rank}: {name} ({prob:.2f}%)",
            icon=folium.Icon(color=icon_color, icon=icon_name, prefix='glyphicon')
        ).add_to(m)

        # Thêm vòng tròn bán kính ảnh hưởng cho Top-1 (25km cấp thành phố)
        if rank == 1:
            folium.Circle(
                location=[lat, lon],
                radius=15000,  # 15km
                color="#E53E3E",
                weight=1.5,
                fill=True,
                fill_color="#FEB2B2",
                fill_opacity=0.3,
                popup="Vùng xác suất tập trung (Bán kính 15km)"
            ).add_to(m)

    if save_html_path:
        m.save(save_html_path)
        print(f"[MapBuilder] Saved interactive map to: {save_html_path}")

    return m


def _format_dist_label(km: float) -> str:
    if km < 1.0:
        return f"{int(round(km * 1000.0))} m"
    return f"{km:.2f} km"


def create_hcmc_v3_map(
    pred_center: Tuple[float, float],
    candidates: List[Dict],
    expected_error_meters: Optional[int] = None,
    status: str = "SUGGESTIONS_ONLY",
    ground_truth: Optional[Tuple[float, float]] = None,
    geoclip_center: Optional[Tuple[float, float]] = None,
    save_html_path: Optional[str] = None,
    selected_poi_id: Optional[str] = None,
    debug_mode: bool = False,
) -> folium.Map:
    """
    Tạo bản đồ Folium hiển thị Top-5 địa điểm gợi ý, hỗ trợ làm nổi bật ghim
    người dùng đã chọn (`selected_poi_id`) và ẩn thông số nội bộ khi `debug_mode=False`.
    """
    p_lat, p_lon = float(pred_center[0]), float(pred_center[1])
    center_lat, center_lon = p_lat, p_lon
    if selected_poi_id:
        for c in candidates or []:
            if str(c.get("poi_id") or "") == str(selected_poi_id):
                center_lat, center_lon = float(c["lat"]), float(c["lon"])
                break

    m = folium.Map(location=[center_lat, center_lon], zoom_start=14, tiles="OpenStreetMap", control_scale=True)

    bounds_pts: List[List[float]] = [[p_lat, p_lon]]
    is_confirmed = str(status or "").upper().startswith(("CONFIRMED", "MATCHED"))
    circle_color = "#16A34A" if is_confirmed else "#EA580C"

    if expected_error_meters and expected_error_meters > 0:
        rad_lbl = _format_dist_label(expected_error_meters / 1000.0)
        circle_tip = (
            f"Bán kính sai số ước lượng: ±{rad_lbl}"
            if debug_mode
            else f"Khu vực gợi ý lân cận (~{rad_lbl})"
        )
        folium.Circle(
            location=[p_lat, p_lon],
            radius=int(expected_error_meters),
            color=circle_color,
            weight=2,
            fill=True,
            fill_color=circle_color,
            fill_opacity=0.10,
            tooltip=circle_tip,
            popup=circle_tip,
        ).add_to(m)

    # GeoCLIP-HCMC cross-check marker shown ONLY in debug_mode
    if debug_mode and geoclip_center is not None:
        gc_lat, gc_lon = float(geoclip_center[0]), float(geoclip_center[1])
        if haversine_distance((p_lat, p_lon), (gc_lat, gc_lon)) > 0.3:
            bounds_pts.append([gc_lat, gc_lon])
            folium.Marker(
                location=[gc_lat, gc_lon],
                tooltip="🧭 GeoCLIP-HCMC đối chứng vùng rộng",
                popup=f"<b>🧭 GeoCLIP-HCMC đối chứng</b><br>Lat: {gc_lat:.6f}, Lon: {gc_lon:.6f}",
                icon=folium.Icon(color="purple", icon="compass", prefix="fa"),
            ).add_to(m)

    # Candidate POI pins
    sel_pid_str = str(selected_poi_id) if selected_poi_id else ""
    for idx, c in enumerate(candidates or [], start=1):
        rank = int(c.get("rank", idx))
        pid = str(c.get("poi_id") or "")
        is_selected = bool(sel_pid_str and pid == sel_pid_str)
        la, lo = float(c["lat"]), float(c["lon"])
        bounds_pts.append([la, lo])

        name_raw = str(c.get("name", "Địa điểm"))
        name_esc = html.escape(name_raw)
        cat_esc = html.escape(str(c.get("category_label") or "Địa điểm"))
        addr_esc = html.escape(str(c.get("address") or c.get("district") or c.get("province") or "TP. Hồ Chí Minh"))
        gmaps_url = c.get("map_url") or c.get("gmaps_url") or f"https://www.google.com/maps?q={la:.6f},{lo:.6f}"

        if is_selected:
            header_bg = "#15803D"
            badge_txt = f"✓ ĐỊA ĐIỂM ĐÃ CHỌN · #{rank}"
        elif debug_mode:
            hyp_id = html.escape(str(c.get("hypothesis_id") or c.get("district") or c.get("province") or ""))
            hyp_sim = c.get("hypothesis_sim")
            sim_line = f" · sim {hyp_sim:.3f}" if isinstance(hyp_sim, (int, float)) else ""
            header_bg = "#DC2626" if rank == 1 else ("#EA580C" if rank == 2 else "#2563EB")
            badge_txt = f"{'⭐ HẠNG 1' if rank == 1 else f'HẠNG #{rank}'} · {hyp_id}{sim_line}"
        else:
            header_bg = "#DC2626" if rank == 1 else ("#EA580C" if rank == 2 else "#2563EB")
            badge_txt = f"⭐ Gợi ý #1" if rank == 1 else f"Gợi ý #{rank}"

        gt_line = ""
        if ground_truth is not None:
            d_gt = haversine_distance((float(ground_truth[0]), float(ground_truth[1])), (la, lo))
            gt_label = "Cách GT thật" if debug_mode else "Cách vị trí thực tế"
            gt_line = f"<p style='margin:2px 0;color:#B91C1C;'><b>{gt_label}:</b> {_format_dist_label(d_gt)}</p>"

        extra_debug_html = ""
        if debug_mode:
            scene_lvl = html.escape(str(c.get("scene_match_level") or "NEUTRAL"))
            dist_m = c.get("distance_to_pred_m")
            dist_pred_txt = f"{dist_m} m" if dist_m is not None else "N/A"
            extra_debug_html = (
                f"<p style='margin:2px 0;color:#475569;'><b>Bối cảnh:</b> {scene_lvl} · <b>Cách tâm cụm:</b> {dist_pred_txt}</p>"
            )

        popup_html = f"""
        <div style="font-family: Arial, sans-serif; width: 250px; font-size: 12px;">
          <div style="background:{header_bg};color:#fff;padding:5px 8px;border-radius:4px;font-weight:bold;">
            {badge_txt}
          </div>
          <div style="padding:6px 2px;">
            <h4 style="margin:4px 0;color:#1E293B;">{name_esc}</h4>
            <p style="margin:2px 0;color:#475569;"><b>Loại hình:</b> {cat_esc}</p>
            <p style="margin:2px 0;color:#334155;"><b>Địa chỉ:</b> {addr_esc}</p>
            {gt_line}
            {extra_debug_html}
            <div style="margin-top:6px;">
              <a href="{html.escape(str(gmaps_url))}" target="_blank" style="background:#16A34A;color:#fff;padding:4px 8px;border-radius:4px;text-decoration:none;font-weight:bold;display:inline-block;">📍 Mở Google Maps</a>
            </div>
          </div>
        </div>
        """

        if is_selected:
            color = "darkgreen"
            icon_name = "ok"
            tip = f"✓ Đã chọn: {name_raw}"
        else:
            color = "red" if rank == 1 else ("orange" if rank == 2 else "blue")
            icon_name = "star" if rank == 1 else ("info-sign" if rank == 2 else "map-marker")
            tip = f"#{rank} {name_raw}"

        folium.Marker(
            location=[la, lo],
            popup=folium.Popup(popup_html, max_width=290),
            tooltip=tip,
            icon=folium.Icon(color=color, icon=icon_name, prefix="glyphicon"),
        ).add_to(m)

    # Ground Truth marker + Error line + Midpoint floating distance badge
    if ground_truth is not None:
        gt_lat, gt_lon = float(ground_truth[0]), float(ground_truth[1])
        bounds_pts.append([gt_lat, gt_lon])
        folium.Marker(
            location=[gt_lat, gt_lon],
            tooltip="🎯 Vị trí thực tế (Ground Truth)",
            popup=f"<b>🎯 Ground Truth</b><br>Lat: {gt_lat:.6f}, Lon: {gt_lon:.6f}",
            icon=folium.Icon(color="green", icon="ok-sign", prefix="glyphicon"),
        ).add_to(m)

        err_km = haversine_distance((gt_lat, gt_lon), (p_lat, p_lon))
        err_txt = _format_dist_label(err_km)
        folium.PolyLine(
            locations=[[gt_lat, gt_lon], [p_lat, p_lon]],
            color="#DC2626",
            weight=3,
            dash_array="7, 7",
            tooltip=f"Sai số AI vs GT: {err_txt}",
        ).add_to(m)

        mid_lat = (gt_lat + p_lat) / 2.0
        mid_lon = (gt_lon + p_lon) / 2.0
        folium.Marker(
            location=[mid_lat, mid_lon],
            icon=folium.DivIcon(
                icon_size=(150, 26),
                icon_anchor=(75, 13),
                html=(
                    f"<div style='background:#991B1B;color:#fff;padding:2px 8px;border-radius:12px;"
                    f"font-size:11px;font-weight:bold;white-space:nowrap;border:1.5px solid #fff;"
                    f"box-shadow:0 1px 4px rgba(0,0,0,0.4);text-align:center;'>"
                    f"📏 Sai số: {err_txt}</div>"
                ),
            ),
        ).add_to(m)

        # Highlight Best-of-Top-5 POI if materially closer to GT than main predicted point
        if candidates:
            best_c = min(candidates, key=lambda c: haversine_distance((gt_lat, gt_lon), (float(c["lat"]), float(c["lon"]))))
            best_km = haversine_distance((gt_lat, gt_lon), (float(best_c["lat"]), float(best_c["lon"])))
            if best_km < err_km * 0.7:
                folium.PolyLine(
                    locations=[[gt_lat, gt_lon], [float(best_c["lat"]), float(best_c["lon"])]],
                    color="#2563EB",
                    weight=2,
                    dash_array="4, 6",
                    tooltip=f"Gợi ý gần GT nhất (#{best_c.get('rank')}: {_format_dist_label(best_km)})",
                ).add_to(m)

    if len(bounds_pts) >= 2:
        m.fit_bounds(bounds_pts, padding=(28, 28))

    sel_legend_line = "✅ Đã chọn &nbsp;|&nbsp; " if selected_poi_id else ""
    if debug_mode:
        legend_body = (
            f"<b>Chú giải bản đồ</b><br>"
            f"{sel_legend_line}🔴 #1 Chính &nbsp;|&nbsp; 🟠 #2 &nbsp;|&nbsp; 🔵 #3..#5 Cụm khác<br>"
            f"🟢 Ground Truth &nbsp;|&nbsp; 🟣 GeoCLIP đối chứng<br>"
            f"⭕ Vùng sai số ước lượng &nbsp;|&nbsp; <span style='color:#DC2626;font-weight:bold;'>- -</span> Đường sai số"
        )
    elif ground_truth is not None:
        legend_body = (
            f"<b>Chú giải bản đồ</b><br>"
            f"{sel_legend_line}🔴 Gợi ý #1 &nbsp;|&nbsp; 🟠 Gợi ý #2 &nbsp;|&nbsp; 🔵 Gợi ý khác<br>"
            f"🟢 Vị trí thực tế &nbsp;|&nbsp; ⭕ Khu vực lân cận &nbsp;|&nbsp; <span style='color:#DC2626;font-weight:bold;'>- -</span> Khoảng cách sai số"
        )
    else:
        legend_body = (
            f"<b>Chú giải bản đồ</b><br>"
            f"{sel_legend_line}🔴 Gợi ý #1 &nbsp;|&nbsp; 🟠 Gợi ý #2 &nbsp;|&nbsp; 🔵 Gợi ý khác<br>"
            f"⭕ Khu vực lân cận ước tính"
        )

    legend_html = f"""
    <div style="position:fixed;bottom:18px;left:18px;z-index:999;background:rgba(255,255,255,0.94);
                padding:8px 11px;border-radius:8px;border:1px solid #CBD5E1;font-size:11px;color:#1E293B;
                box-shadow:0 2px 6px rgba(0,0,0,0.18);line-height:1.45;">
      {legend_body}
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    if save_html_path:
        m.save(save_html_path)
    return m
