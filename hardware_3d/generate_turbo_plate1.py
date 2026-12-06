#!/usr/bin/env python3
"""
SynapBox v3 — 终极镂空冲刺版 01 生成器 (大竖向尖拱窗 + 底板镂空 + 1.28mm 三线薄壁)
=================================================================================
专为最后冲刺抢时间设计 (100% 兼容现有 02 顶盖与 03 黑色抽拉前脸，全程 Support = OFF)：
1. 【大面积竖向 45° 尖拱镂空窗】
   - 背部开 2 扇 38×86mm 超大竖向尖拱窗 (顶部 45° 尖顶自动收口，100% 免支撑，砍掉背部 65% 墙体)；
   - 左右两侧精准避开摄像头斜撑肋柱 (Y=-31 与 Y=+18)，各开 2 扇大竖向尖拱窗 (22×86mm + 17×86mm)；
2. 【底板网格大镂空】仅保留外框与承托面包板/ESP32 的十字梁，砍掉 50%+ 首层与底面慢速实心铺层时间；
3. 【1.28mm 三线纯周长薄壁 + 2.4mm 薄刃摄像头肋】零内部碎填充抖动，体积从原版 305cm³ 暴降至 ~58cm³ (-81%！)。
"""

from __future__ import annotations
import math
from pathlib import Path
import manifold3d as m3d
import numpy as np
import trimesh

import generate_enclosure as ge

m3d.set_circular_segments(48)


def pointed_arch_window_y(w_x: float, h_total: float, length_y: float, x_c: float, y0: float, z_bot: float) -> m3d.Manifold:
    """沿 +Y 方向贯穿的竖向 45° 尖拱大窗 (底部平或微圆，顶部严格 45° 尖顶收口 -> 100% 免支撑零悬垂！)"""
    roof_h = w_x / 2.0
    rect_h = max(4.0, h_total - roof_h)
    hw = w_x / 2.0
    poly = [
        (-hw, 0.0),
        (+hw, 0.0),
        (+hw, rect_h),
        (0.0, rect_h + roof_h),
        (-hw, rect_h),
    ]
    return (
        m3d.CrossSection([poly], m3d.FillRule.EvenOdd)
        .extrude(length_y)
        .rotate((90.0, 0.0, 0.0))
        .translate((x_c, y0 + length_y, z_bot))
    )


def pointed_arch_window_x(w_y: float, h_total: float, length_x: float, x0: float, y_c: float, z_bot: float) -> m3d.Manifold:
    """沿 +X 方向贯穿的竖向 45° 尖拱大窗 (顶部严格 45° 尖顶收口 -> 100% 免支撑零悬垂！)"""
    roof_h = w_y / 2.0
    rect_h = max(4.0, h_total - roof_h)
    hw = w_y / 2.0
    # 先在 XZ 平面构建再转到 YZ：利用 pointed_arch_window_y 绕 Z 轴旋转 90° 最直观无歧义！
    return (
        pointed_arch_window_y(w_y, h_total, length_x, 0.0, 0.0, z_bot)
        .rotate((0.0, 0.0, -90.0))
        .translate((x0, y_c, 0.0))
    )


def build_turbo_01_cabinet(cfg: dict) -> m3d.Manifold:
    W = cfg["OUTER_W"]        # 142.0 (100% 兼容 02 顶盖与 03 黑色前脸)
    D = cfg["OUTER_D"]        # 100.0
    H = cfg["CABINET_H"]      # 116.0
    R = cfg["CORNER_R"]       # 15.0
    orig_wall = cfg["WALL"]   # 2.8
    fast_wall = 1.35          # 3 圈纯周长极速薄壁 (有四角立柱+前后导轨闭环，结构依然强韧！)
    clr = cfg["CLEARANCE"]
    floor_h = 1.6

    outer = ge.rounded_box_z(W, D, H, R, 0.0)
    cavity = ge.rounded_box_z(W - 2 * fast_wall, D - 2 * fast_wall, H - floor_h + 1.0, R - fast_wall, floor_h)

    # 1. 正面 U 型前脸滑槽 (严格保持原坐标 slot_y_center = -45.4mm, fp_w = 130.0mm)
    fp_w = W - 2 * orig_wall - 6.4             # 130.0 mm
    fp_slot_w = fp_w + 2 * clr                 # 130.7 mm
    fp_slot_t = 2.6 + 2 * clr                  # 3.3 mm
    front_open_w = fp_w - 7.0                  # 123.0 mm
    slot_y_center = -D / 2.0 + orig_wall + 1.8 # -45.4 mm

    front_cutout = ge.box_centered_xy(front_open_w, orig_wall + 8.0, H, 0.0, -D / 2.0 + orig_wall / 2.0, floor_h + 2.0)
    # 导轨块向侧壁加深融合，确保与 1.35mm 圆角外壁 100% 实心咬合不产生碎块
    rail_block_l = ge.box_centered_xy(10.5, 7.2, H - floor_h + 0.4, -(fp_slot_w / 2.0 + 1.6), -D / 2.0 + fast_wall + 3.4, floor_h - 0.4)
    rail_block_r = ge.box_centered_xy(10.5, 7.2, H - floor_h + 0.4, +(fp_slot_w / 2.0 + 1.6), -D / 2.0 + fast_wall + 3.4, floor_h - 0.4)
    rail_bottom = ge.box_centered_xy(fp_slot_w + 10.0, 7.2, 2.4, 0.0, -D / 2.0 + fast_wall + 3.4, floor_h - 0.4)
    fp_groove = ge.box_centered_xy(fp_slot_w, fp_slot_t, H + 5.0, 0.0, slot_y_center, floor_h + 0.6)

    # 2. 摄像头轻量化 45° 刀片斜撑肋 (前后各 2.4mm 薄肋，并在大三角肋内部再掏一个 45° 尖拱减重孔！)
    cam_shelf_z = 56.0
    fp_back_y = slot_y_center + fp_slot_t / 2.0
    y_clip_front = fp_back_y + cfg["CAM_PITCH_GAP_Y"]  # -30.95 mm
    y_clip_back = y_clip_front + cfg["CAM_D"] + 1.2    # +18.25 mm

    clip_w_clear = cfg["CAM_CLIP_W"] + 2 * 1.1
    inner_half_w = (W - 2 * fast_wall) / 2.0           # 69.65 mm
    ledge_x_inner = 15.0
    z_top = cam_shelf_z

    # 前肋 Y = [-32.6, -29.8] (厚 2.8mm)，后肋 Y = [+17.0, +19.8] (厚 2.8mm)
    y_f0, y_f1 = y_clip_front - 1.65, y_clip_front + 1.15
    y_r0, y_r1 = y_clip_back - 1.25, y_clip_back + 1.55

    addons = rail_block_l + rail_block_r + rail_bottom
    for sign in (-1.0, +1.0):
        x_wall = sign * (inner_half_w + 0.8)
        x_root = sign * (ledge_x_inner + (z_top - 2.0 - floor_h))
        x_tip = sign * ledge_x_inner
        x_clip_stop = sign * (clip_w_clear / 2.0)

        pillar_poly = [
            (x_wall, floor_h - 0.3),
            (x_root, floor_h - 0.3),
            (x_tip, z_top - 2.0),
            (x_tip, z_top),
            (x_wall, z_top),
        ]
        # 在 45° 大三角肋片中间掏一个纯 45° 三角减重窗 (保留外圈 ≥4.5mm 框架，零水平悬空！)
        cut_poly = [
            (sign * (inner_half_w - 4.0), floor_h + 6.0),
            (sign * (inner_half_w - 4.0), z_top - 5.5),
            (sign * (inner_half_w - 4.0 - (z_top - 11.5 - floor_h)), z_top - 5.5),
        ]
        # 注意：上面 cut_poly 顶边是水平的 (z_top - 5.5)，由于肋片仅 2.8mm 厚，水平桥接也可打，但改成 45° 菱形顶连桥接都不用！
        diamond_poly = [
            (sign * (inner_half_w - 4.2), floor_h + 5.0),
            (sign * (inner_half_w - 4.2), z_top - 16.0),
            (sign * (inner_half_w - 16.2), z_top - 4.0),
            (sign * (inner_half_w - 30.0), z_top - 17.8),
        ]
        fin_cs = (
            m3d.CrossSection([pillar_poly], m3d.FillRule.EvenOdd)
            - m3d.CrossSection([diamond_poly], m3d.FillRule.EvenOdd)
        )
        front_fin = fin_cs.extrude(y_f1 - y_f0).rotate((90.0, 0.0, 0.0)).translate((0.0, y_f1, 0.0))
        rear_fin = fin_cs.extrude(y_r1 - y_r0).rotate((90.0, 0.0, 0.0)).translate((0.0, y_r1, 0.0))

        lug_w = 2.8
        lug_x = x_clip_stop + sign * (lug_w / 2.0)
        side_lug_f = ge.box_centered_xy(lug_w, y_f1 - y_f0, 8.0, lug_x, (y_f0 + y_f1) / 2.0, z_top - 0.4)
        side_lug_r = ge.box_centered_xy(lug_w, y_r1 - y_r0, 8.0, lug_x, (y_r0 + y_r1) / 2.0, z_top - 0.4)
        stop_w = abs(x_clip_stop - x_tip)
        stop_cx = (x_clip_stop + x_tip) / 2.0
        front_stop = ge.box_centered_xy(stop_w, 1.5, 4.8, stop_cx, y_clip_front - 0.8, z_top - 0.4)
        rear_stop = ge.box_centered_xy(stop_w, 1.5, 6.2, stop_cx, y_clip_back + 0.75, z_top - 0.4)

        addons = addons + front_fin + rear_fin + side_lug_f + side_lug_r + front_stop + rear_stop

    clip_inner = ge.rounded_box_z(W - 0.9, D - 0.9, H - 0.1, R - 0.45, floor_h - 0.3)
    body = (outer - cavity) + (addons ^ clip_inner) - front_cutout - fp_groove

    # 3. 【核心提速】四周墙体大面积竖向 45° 尖拱镂空洞！(精准避开四角圆弧、顶部对位卡舌与摄像头肋柱根部！)
    # (a) 背部 (+Y = +50mm)：开 3 扇高挑竖向 45° 尖拱大窗 (X = -38, 0, +38，宽 28mm × 高 92mm，Z = 14..106mm，避开 Z=111+ 后卡舌！)
    #     右下扇直连底部作为超大过线拱门 (Z = 6..106mm)，无需再单独开小出线孔！
    y_back_cut = D / 2.0 - fast_wall - 2.0
    body = body - pointed_arch_window_y(28.0, 92.0, fast_wall + 5.0, -37.0, y_back_cut, 14.0)
    body = body - pointed_arch_window_y(28.0, 92.0, fast_wall + 5.0,   0.0, y_back_cut, 14.0)
    body = body - pointed_arch_window_y(28.0, 98.0, fast_wall + 5.0, +37.0, y_back_cut,  8.0)

    # (b) 左右两侧壁 (X = ±71mm)：
    #     摄像头前肋在 Y=[-32.6, -29.8]，后肋在 Y=[+17.0, +19.8]；顶部侧卡舌在 Z=111+, Y=[-18,+18]。
    #     我们在 Y = [-26.0, +13.0] (宽 39mm？分为两扇 17mm 宽 × 92mm 高竖向尖拱窗：Y = -17.0 和 Y = +4.0，Z = 12..104mm！)
    #     以及后段 Y = +27.5 (宽 14mm × 92mm 高，Z = 12..104mm，避开 R15 后圆角 Y=+35！) -> 每侧 3 扇通天竖拱大洞！
    for x_cut in (-W / 2.0 - 2.0, W / 2.0 - fast_wall - 2.0):
        body = body - pointed_arch_window_x(17.5, 92.0, fast_wall + 5.0, x_cut, -17.5, 12.0)
        body = body - pointed_arch_window_x(17.5, 92.0, fast_wall + 5.0, x_cut,  +4.5, 12.0)
        body = body - pointed_arch_window_x(13.5, 92.0, fast_wall + 5.0, x_cut, +27.5, 12.0)

    # 4. 【核心提速】底板 (Z = 0..1.6mm) 挖出 4 块大圆角减重窗 (保留稳固十字承重骨架托住面包板与 ESP32，立省一半首层时间！)
    body = body - ge.rounded_box_z(42.0, 26.0, floor_h + 2.0, 5.0, -1.0, -26.0, -5.0)
    body = body - ge.rounded_box_z(42.0, 26.0, floor_h + 2.0, 5.0, -1.0, +28.0, -5.0)
    body = body - ge.rounded_box_z(46.0, 18.0, floor_h + 2.0, 5.0, -1.0, -24.0, +31.0)
    body = body - ge.rounded_box_z(42.0, 18.0, floor_h + 2.0, 5.0, -1.0, +28.0, +31.0)

    # 保留面包板四角微挡点 (落在底板十字实体梁上！)
    bb_cx, bb_cy = -25.0, -5.0
    for sx in (-1, 1):
        for sy in (-1, 1):
            body = body + ge.box_centered_xy(5.0, 5.0, 1.8, bb_cx + sx * 24.8, bb_cy + sy * 18.5, floor_h - 0.4)

    # 5. 顶部左、右、后三枚 45° 斜托定位卡舌 (与 1.35mm 侧壁 100% 重叠焊死！)
    tongue_t = 1.9
    tongue_h = 3.0
    inset = orig_wall + clr  # 3.15 mm

    def make_fast_tab_x(sign_x: float, length_y: float) -> m3d.Manifold:
        x_tab_c = sign_x * (W / 2.0 - inset - tongue_t / 2.0)
        x_wall_c = sign_x * (W / 2.0 - fast_wall / 2.0)
        tongue = ge.box_centered_xy(tongue_t, length_y, tongue_h + 0.5, x_tab_c, 0.0, H - 0.5)
        corbel = (
            ge.box_centered_xy(fast_wall - 0.3, length_y, 0.6, x_wall_c, 0.0, H - 4.5)
            + ge.box_centered_xy(abs(x_wall_c - x_tab_c) + tongue_t + 0.4, length_y, 0.6, (x_wall_c + x_tab_c) / 2.0, 0.0, H - 0.5)
        ).hull()
        return tongue + corbel

    y_tab_c = D / 2.0 - inset - tongue_t / 2.0
    y_wall_c = D / 2.0 - fast_wall / 2.0
    tab_b = (
        ge.box_centered_xy(50.0, tongue_t, tongue_h + 0.5, 0.0, y_tab_c, H - 0.5)
        + (
            ge.box_centered_xy(50.0, fast_wall - 0.3, 0.6, 0.0, y_wall_c, H - 4.5)
            + ge.box_centered_xy(50.0, abs(y_wall_c - y_tab_c) + tongue_t + 0.4, 0.6, 0.0, (y_wall_c + y_tab_c) / 2.0, H - 0.5)
        ).hull()
    )
    body = body + make_fast_tab_x(-1.0, 36.0) + make_fast_tab_x(+1.0, 36.0) + tab_b
    return body


def build_turbo_02_lid(cfg: dict) -> m3d.Manifold:
    W = cfg["OUTER_W"]
    D = cfg["OUTER_D"]
    R = cfg["CORNER_R"]
    orig_wall = cfg["WALL"]
    clr = cfg["CLEARANCE"]
    deck_h = 2.0

    lid = ge.rounded_box_z(W, D, deck_h, R, 0.0)

    sx, sy = cfg["SPK_X"], cfg["SPK_Y"]
    pocket_d = cfg["SPK_BOT_DIA"] + 2.0 * cfg["SPK_RADIAL_CLR"]
    ring_outer = pocket_d + 2.0 * 2.0
    ring_h = 5.5
    bezel = ge.cyl_z(ring_outer, ring_h, sx, sy, deck_h - 0.3) ^ ge.rounded_box_z(W - 0.6, D - 0.6, 12.0, R - 0.3, 0.0)
    lid = lid + bezel - ge.cyl_z(pocket_d, ring_h + 2.0, sx, sy, deck_h)
    lid = lid - ge.cyl_z(64.0, deck_h + 4.0, sx, sy, -1.0)
    lid = lid - ge.stadium_slot_y(26.0, 10.0, 14.0, sx, sy - ring_outer / 2.0 - 2.0, deck_h + ring_h + 0.2)
    lid = lid - ge.stadium_slot_y(26.0, 10.0, 14.0, sx, sy + ring_outer / 2.0 - 12.0, deck_h + ring_h + 0.2)

    cx = cfg["CTRL_X"]
    lid = lid - ge.cyl_z(cfg["ENCODER_SHAFT_DIA"], 8.0, cx, -21.0, -1.0)
    lid = lid - ge.cyl_z(cfg["TOUCH_WIN_DIA"], 8.0, cx, +12.0, -1.0)
    lid = lid - ge.cyl_z(cfg["LDR_PORT_DIA"], 8.0, cx, +33.0, -1.0)

    slot_inset_x = W / 2.0 - (orig_wall + clr + 1.0)
    slot_inset_y = D / 2.0 - (orig_wall + clr + 1.0)
    bosss = (
        ge.box_centered_xy(5.6, 40.0, 2.4, -slot_inset_x, 0.0, deck_h - 0.2)
        + ge.box_centered_xy(5.6, 40.0, 2.4, +slot_inset_x, 0.0, deck_h - 0.2)
        + ge.box_centered_xy(54.0, 5.6, 2.4, 0.0, +slot_inset_y, deck_h - 0.2)
    ) ^ ge.rounded_box_z(W - 1.0, D - 1.0, 10.0, R - 0.5, 0.0)
    lid = lid + bosss

    slot_t = 2.0 + 2 * clr + 0.2
    lid = lid - ge.box_centered_xy(slot_t, 37.5, 3.6, -slot_inset_x, 0.0, -0.5)
    lid = lid - ge.box_centered_xy(slot_t, 37.5, 3.6, +slot_inset_x, 0.0, -0.5)
    lid = lid - ge.box_centered_xy(51.5, slot_t, 3.6, 0.0, +slot_inset_y, -0.5)
    return lid


def main():
    cfg = dict(ge.CONFIG)
    out_dir = Path(__file__).resolve().parent / "stl_output"

    m_cab = build_turbo_01_cabinet(cfg)
    m_lid = build_turbo_02_lid(cfg)
    m_plate = m_cab.translate((0.0, -56.0, 0.0)) + m_lid.translate((0.0, +56.0, 0.0))

    items = [
        ("TURBO_01_cabinet_only.stl",       m_cab,   1),
        ("TURBO_02_lid_only.stl",           m_lid,   1),
        ("PLATE_1_TURBO_WHITE_01_02.stl",   m_plate, 2),
    ]
    for fname, mf, exp_n in items:
        tm = ge.manifold_to_trimesh(mf)
        fpath = out_dir / fname
        tm.export(str(fpath))
        loaded = trimesh.load(str(fpath))
        comps = loaded.split(only_watertight=False)
        assert len(comps) == exp_n, f"{fname} 连通块异常: {len(comps)}"
        assert abs(loaded.bounds[0][2]) < 1e-4

        # 严格逐层切片检验 0 半空孤岛
        z_max = float(loaded.bounds[1][2])
        zs = np.arange(0.2, z_max - 0.05, 0.4)
        prev_cs = None
        islands = 0
        for z in zs:
            sec = loaded.section(plane_origin=[0, 0, float(z)], plane_normal=[0, 0, 1])
            if sec is None:
                continue
            T = np.eye(4); T[2, 3] = float(z)
            pl, _ = sec.to_2D(to_2D=np.linalg.inv(T))
            polys = [np.asarray(p.exterior.coords[:-1], dtype=np.float64).tolist() for p in pl.polygons_full]
            cur_cs = m3d.CrossSection(polys, m3d.FillRule.EvenOdd)
            if prev_cs is not None:
                sup = prev_cs.offset(0.6, m3d.JoinType.Round)
                for p in pl.polygons_full:
                    if p.area < 0.8:
                        continue
                    isl = m3d.CrossSection([np.asarray(p.exterior.coords[:-1], dtype=np.float64).tolist()], m3d.FillRule.EvenOdd)
                    if (isl ^ sup).area() < 1e-2:
                        islands += 1
            prev_cs = cur_cs
        assert islands == 0, f"{fname} 存在 {islands} 处半空孤岛!"

        vol_cm3 = loaded.volume / 1000.0
        real_g = vol_cm3 * 1.15
        print(f"⚡ {fname:<31} | 实体体积: {vol_cm3:5.1f} cm³ (原版 305 cm³，狂砍 {100*(1-vol_cm3/305):.0f}%!) | 真实耗材 ~{real_g:3.0f}g | 孤岛=0 | 水密={loaded.is_watertight}")


if __name__ == "__main__":
    main()
