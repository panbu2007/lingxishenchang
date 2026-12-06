#!/usr/bin/env python3
"""
SynapBox v3 — 双机并行终极拆分版 01 生成器 (SPLIT_01A_LOWER.stl + SPLIT_01B_UPPER.stl)
========================================================================================
神级拆分点：恰好沿 Z = 56.0mm (摄像头承重台面高度) 将 01 水平一分为二！
1. 【砍掉全部 45° 斜撑！】因为上段 `SPLIT_01B_UPPER` 底面直接平贴热床 Z=0，摄像头承重台直接就是首层平底板，
   省去全部斜撑体积，上下两件各自高度仅 ~60mm、体积各仅 ~28 cm³ (~32g)！
2. 【双机并行 25-30 分钟出齐】两台 H2D 一台打 `SPLIT_01A_LOWER.stl`，一台打 `SPLIT_01B_UPPER.stl`，耗时直接腰斩！
3. 【双重免胶锁死】上下段自带左/右/后三向子母对位卡舌咬合；且原有的整块 `03` 黑色前脸面板 (109.2mm 高)
   从上段滑槽一直插穿到下段滑槽底部，像一根贯穿全高的插销把上下两半彻底锁成一体！
4. 【100% 原尺寸兼容】与现有的 `02` 顶盖 (`TURBO_02_lid_only.stl` / `02_top_deck_lid.stl`) 及 `PLATE_2` 黑色前脸完全兼容！
"""

from __future__ import annotations
from pathlib import Path
import manifold3d as m3d
import numpy as np
import trimesh

import generate_enclosure as ge
import generate_turbo_plate1 as gt

m3d.set_circular_segments(48)


def make_wall_tabs(W: float, D: float, fast_wall: float, orig_wall: float, clr: float, z_top: float) -> m3d.Manifold:
    """在箱体顶端 z_top 生成左、右、后三枚免支撑 45° 斜托子母对位凸舌"""
    tongue_t = 1.9
    tongue_h = 3.0
    inset = orig_wall + clr  # 3.15 mm

    def tab_x(sign_x: float, length_y: float) -> m3d.Manifold:
        x_tab_c = sign_x * (W / 2.0 - inset - tongue_t / 2.0)
        x_wall_c = sign_x * (W / 2.0 - fast_wall / 2.0)
        tongue = ge.box_centered_xy(tongue_t, length_y, tongue_h + 0.5, x_tab_c, 0.0, z_top - 0.5)
        corbel = (
            ge.box_centered_xy(fast_wall - 0.3, length_y, 0.5, x_wall_c, 0.0, z_top - 4.5)
            + ge.box_centered_xy(abs(x_wall_c - x_tab_c) + tongue_t + 0.4, length_y, 0.45, (x_wall_c + x_tab_c) / 2.0, 0.0, z_top - 0.5)
        ).hull()
        return tongue + corbel

    y_tab_c = D / 2.0 - inset - tongue_t / 2.0
    y_wall_c = D / 2.0 - fast_wall / 2.0
    tab_b = (
        ge.box_centered_xy(50.0, tongue_t, tongue_h + 0.5, 0.0, y_tab_c, z_top - 0.5)
        + (
            ge.box_centered_xy(50.0, fast_wall - 0.3, 0.5, 0.0, y_wall_c, z_top - 4.5)
            + ge.box_centered_xy(50.0, abs(y_wall_c - y_tab_c) + tongue_t + 0.4, 0.45, 0.0, (y_wall_c + y_tab_c) / 2.0, z_top - 0.5)
        ).hull()
    )
    tabs_raw = tab_x(-1.0, 36.0) + tab_x(+1.0, 36.0) + tab_b
    return tabs_raw ^ ge.rounded_box_z(W - 0.1, D - 0.1, z_top + 10.0, 14.95, 0.0)


def build_split_01a_lower(cfg: dict) -> m3d.Manifold:
    """
    文件 A: 下半舱 (Z = 0 .. 56.0mm，总高 59.0mm 含卡舌)
    容纳：2.42寸 OLED 下半滑槽 + 170 孔面包板 + ESP32-S3 + 竖拱减重窗 + 底板十字镂空
    """
    W = cfg["OUTER_W"]        # 142.0
    D = cfg["OUTER_D"]        # 100.0
    H_low = 54.2              # 加上 01B 底板 1.8mm 后恰好等于 Z = 56.0mm 摄像头台面基准高！
    R = cfg["CORNER_R"]       # 15.0
    orig_wall = cfg["WALL"]   # 2.8
    fast_wall = 1.35
    clr = cfg["CLEARANCE"]
    floor_h = 1.6

    outer = ge.rounded_box_z(W, D, H_low, R, 0.0) + ge.rounded_box_z(W, 28.0, H_low, 11.0, 0.0, 0.0, -D / 2.0 + 14.0)
    cavity = ge.rounded_box_z(W - 2 * fast_wall, D - 2 * fast_wall, H_low - floor_h + 1.0, R - fast_wall, floor_h)

    fp_w = W - 2 * orig_wall - 6.4             # 130.0 mm
    fp_slot_w = fp_w + 2 * clr                 # 130.7 mm
    fp_slot_t = 2.6 + 2 * clr                  # 3.3 mm
    front_open_w = fp_w - 7.0                  # 123.0 mm
    slot_y_center = -D / 2.0 + orig_wall + 1.8 # -45.4 mm

    front_cutout = ge.box_centered_xy(front_open_w, orig_wall + 8.0, H_low + 2.0, 0.0, -D / 2.0 + orig_wall / 2.0, floor_h + 2.0)
    rail_block_l = ge.box_centered_xy(10.5, 7.2, H_low - floor_h, -(fp_slot_w / 2.0 + 1.6), -D / 2.0 + fast_wall + 3.4, floor_h - 0.4)
    rail_block_r = ge.box_centered_xy(10.5, 7.2, H_low - floor_h, +(fp_slot_w / 2.0 + 1.6), -D / 2.0 + fast_wall + 3.4, floor_h - 0.4)
    rail_bottom = ge.box_centered_xy(fp_slot_w + 10.0, 7.2, 2.4, 0.0, -D / 2.0 + fast_wall + 3.4, floor_h - 0.4)
    fp_groove = ge.box_centered_xy(fp_slot_w, fp_slot_t, H_low + 5.0, 0.0, slot_y_center, floor_h + 0.6)

    clip_inner = ge.rounded_box_z(W - 0.9, D - 0.9, H_low - 0.05, 10.6, floor_h - 0.3)
    body = (outer - cavity) + ((rail_block_l + rail_block_r + rail_bottom) ^ clip_inner) - front_cutout - fp_groove

    # 背部 3 扇 45° 尖拱竖洞 (Z = 10..47mm，留足顶部圈梁与卡舌！右下扇 Z=6..47mm 直通穿线)
    y_back_cut = D / 2.0 - fast_wall - 2.0
    body = body - gt.pointed_arch_window_y(28.0, 36.0, fast_wall + 5.0, -37.0, y_back_cut, 11.0)
    body = body - gt.pointed_arch_window_y(28.0, 36.0, fast_wall + 5.0,   0.0, y_back_cut, 11.0)
    body = body - gt.pointed_arch_window_y(28.0, 40.0, fast_wall + 5.0, +37.0, y_back_cut,  7.0)

    # 左右两侧各 2 扇大竖向 45° 尖拱洞
    for x_cut in (-W / 2.0 - 2.0, W / 2.0 - fast_wall - 2.0):
        body = body - gt.pointed_arch_window_x(26.0, 37.0, fast_wall + 5.0, x_cut, -16.0, 10.0)
        body = body - gt.pointed_arch_window_x(24.0, 37.0, fast_wall + 5.0, x_cut, +18.0, 10.0)

    # 底板 4 窗大镂空 (省一半首层时间) + 面包板四角微定位点
    body = body - ge.rounded_box_z(42.0, 26.0, floor_h + 2.0, 5.0, -1.0, -26.0, -5.0)
    body = body - ge.rounded_box_z(42.0, 26.0, floor_h + 2.0, 5.0, -1.0, +28.0, -5.0)
    body = body - ge.rounded_box_z(46.0, 18.0, floor_h + 2.0, 5.0, -1.0, -24.0, +31.0)
    body = body - ge.rounded_box_z(42.0, 18.0, floor_h + 2.0, 5.0, -1.0, +28.0, +31.0)

    bb_cx, bb_cy = -25.0, -5.0
    for sx in (-1, 1):
        for sy in (-1, 1):
            body = body + ge.box_centered_xy(5.0, 5.0, 1.8, bb_cx + sx * 24.8, bb_cy + sy * 18.5, floor_h - 0.4)

    # 顶部 (Z = 56.0mm) 三向子母对位卡舌，直接插入上半舱底部盲槽！
    body = body + make_wall_tabs(W, D, fast_wall, orig_wall, clr, H_low)
    return body


def build_split_01b_upper(cfg: dict) -> m3d.Manifold:
    """
    文件 B: 上半舱 (局部 Z = 0 .. 60.0mm，对应组装高度 Z = 56.0 .. 116.0mm，总高 63.0mm 含顶卡舌)
    神级优势：局部 Z = 0..1.8mm 直接平贴热床打出摄像头承重台 (零斜撑！)，前部完全镂空供 2.42寸OLED 与前脸畅通滑过！
    """
    W = cfg["OUTER_W"]        # 142.0
    D = cfg["OUTER_D"]        # 100.0
    H_up = cfg["CABINET_H"] - 54.2  # 61.8 mm (底板 1.8mm 顶面恰好位于 Z = 56.0mm！)
    R = cfg["CORNER_R"]       # 15.0
    orig_wall = cfg["WALL"]   # 2.8
    fast_wall = 1.35
    clr = cfg["CLEARANCE"]
    shelf_t = 1.8             # 平贴热床 Z=0 的摄像头承重底板厚度

    outer = ge.rounded_box_z(W, D, H_up, R, 0.0) + ge.rounded_box_z(W, 28.0, H_up, 11.0, 0.0, 0.0, -D / 2.0 + 14.0)
    cavity = ge.rounded_box_z(W - 2 * fast_wall, D - 2 * fast_wall, H_up - shelf_t + 1.0, R - fast_wall, shelf_t)

    fp_w = W - 2 * orig_wall - 6.4             # 130.0 mm
    fp_slot_w = fp_w + 2 * clr                 # 130.7 mm
    fp_slot_t = 2.6 + 2 * clr                  # 3.3 mm
    front_open_w = fp_w - 7.0                  # 123.0 mm
    slot_y_center = -D / 2.0 + orig_wall + 1.8 # -45.4 mm

    # 正面从 Z=0 到顶全程贯通开口 + 左右滑槽导轨 (让整块 03 黑色前脸从 01B 顺滑直穿进入下方 01A！)
    front_cutout = ge.box_centered_xy(front_open_w, orig_wall + 8.0, H_up + 4.0, 0.0, -D / 2.0 + orig_wall / 2.0, -1.0)
    rail_block_l = ge.box_centered_xy(10.5, 7.2, H_up - 0.2, -(fp_slot_w / 2.0 + 1.6), -D / 2.0 + fast_wall + 3.4, 0.0)
    rail_block_r = ge.box_centered_xy(10.5, 7.2, H_up - 0.2, +(fp_slot_w / 2.0 + 1.6), -D / 2.0 + fast_wall + 3.4, 0.0)
    fp_groove = ge.box_centered_xy(fp_slot_w, fp_slot_t, H_up + 4.0, 0.0, slot_y_center, -1.0)

    # 底板 (Z = 0..1.8mm) 精准掏空：
    # 1) 前部 Y = [-46, -32.8] 全宽打通 (避让前脸及 OLED 排针)
    # 2) 中央 X = [-13, +13] 打通 + 后半部 Y = [+20.5, +46] 大镂空 (过摄像头 USB 线与右侧编码器杜邦线，且减掉 65% 底板面积！)
    fp_back_y = slot_y_center + fp_slot_t / 2.0        # -43.75 mm
    y_clip_front = fp_back_y + cfg["CAM_PITCH_GAP_Y"]  # -30.95 mm
    y_clip_back = y_clip_front + cfg["CAM_D"] + 1.2    # +18.25 mm
    clip_w_clear = cfg["CAM_CLIP_W"] + 2 * 1.1         # 46.7 mm

    front_floor_open = ge.box_centered_xy(front_open_w, 16.0, shelf_t + 2.0, 0.0, -40.8, -1.0)
    center_wire_slot = ge.rounded_box_z(26.0, 62.0, shelf_t + 2.0, 5.0, -1.0, 0.0, -2.0)
    rear_floor_open = ge.rounded_box_z(112.0, 22.0, shelf_t + 2.0, 5.0, -1.0, 0.0, +32.0)
    # 左右外侧空白底板也挖 2 个圆角减重窗 (保留稳固外框与承托摄像头的双跑道板！)
    side_floor_l = ge.rounded_box_z(28.0, 38.0, shelf_t + 2.0, 5.0, -1.0, -46.0, -6.0)
    side_floor_r = ge.rounded_box_z(28.0, 38.0, shelf_t + 2.0, 5.0, -1.0, +46.0, -6.0)

    # 摄像头 44.5×48mm 折叠夹限位挡点 (直接长在 Z=1.8mm 平底板上，高仅 6.5mm，支持摄像头 -25°~+15° 自由俯仰！)
    cam_lugs = m3d.Manifold()
    for sign in (-1.0, +1.0):
        lx = sign * (clip_w_clear / 2.0 + 1.5)
        sx_stop = sign * 18.0
        cam_lugs = (
            cam_lugs
            + ge.box_centered_xy(3.0, 32.0, 6.5, lx, (y_clip_front + y_clip_back) / 2.0, shelf_t - 0.3)
            + ge.box_centered_xy(8.0, 2.0, 4.8, sx_stop, y_clip_front - 1.0, shelf_t - 0.3)
            + ge.box_centered_xy(8.0, 2.2, 6.2, sx_stop, y_clip_back + 1.1, shelf_t - 0.3)
        )

    # 底部边缘左/右/后三道对位母槽 (用来扣在下半舱 01A 顶部的凸舌上！局部加 2.4mm 高内衬凸条)
    slot_inset_x = W / 2.0 - (orig_wall + clr + 1.0)
    slot_inset_y = D / 2.0 - (orig_wall + clr + 1.0)
    bosss = (
        ge.box_centered_xy(5.8, 40.0, 4.4, -slot_inset_x + 0.6, 0.0, 0.0)
        + ge.box_centered_xy(5.8, 40.0, 4.4, +slot_inset_x - 0.6, 0.0, 0.0)
        + ge.box_centered_xy(54.0, 5.8, 4.4, 0.0, +slot_inset_y - 0.6, 0.0)
    )
    clip_inner = ge.rounded_box_z(W - 0.8, D - 0.8, H_up - 0.05, 10.6, 0.0)

    body = (outer - cavity) + ((rail_block_l + rail_block_r + cam_lugs + bosss) ^ clip_inner)
    body = body - front_cutout - fp_groove - front_floor_open - center_wire_slot - rear_floor_open - side_floor_l - side_floor_r

    # 挖出底部左/右/后三道母槽 (宽 2.55mm × 深 3.6mm)
    slot_t = 1.9 + 2 * clr + 0.15
    body = body - ge.box_centered_xy(slot_t, 37.5, 4.1, -slot_inset_x, 0.0, -0.5)
    body = body - ge.box_centered_xy(slot_t, 37.5, 4.1, +slot_inset_x, 0.0, -0.5)
    body = body - ge.box_centered_xy(51.5, slot_t, 4.1, 0.0, +slot_inset_y, -0.5)

    # 背部与左右两侧大面积竖向 45° 尖拱洞 (局部 Z = 8.0 .. 52.0mm，留足底部母槽凸台与顶部公卡舌！)
    y_back_cut = D / 2.0 - fast_wall - 2.0
    body = body - gt.pointed_arch_window_y(28.0, 43.0, fast_wall + 5.0, -37.0, y_back_cut, 8.0)
    body = body - gt.pointed_arch_window_y(28.0, 43.0, fast_wall + 5.0,   0.0, y_back_cut, 8.0)
    body = body - gt.pointed_arch_window_y(28.0, 43.0, fast_wall + 5.0, +37.0, y_back_cut, 8.0)

    for x_cut in (-W / 2.0 - 2.0, W / 2.0 - fast_wall - 2.0):
        body = body - gt.pointed_arch_window_x(26.0, 43.0, fast_wall + 5.0, x_cut, -16.0, 8.0)
        body = body - gt.pointed_arch_window_x(24.0, 43.0, fast_wall + 5.0, x_cut, +18.0, 8.0)

    # 顶部 (局部 Z = 60.0mm) 三向子母对位卡舌，无缝扣合原有的 02 声盘顶盖！
    body = body + make_wall_tabs(W, D, fast_wall, orig_wall, clr, H_up)
    return body


def main():
    cfg = dict(ge.CONFIG)
    out_dir = Path(__file__).resolve().parent / "stl_output"

    m_low = build_split_01a_lower(cfg)
    m_up = build_split_01b_upper(cfg)

    # 校验上下两段组装后零干涉 + 与 03 黑色前脸、02 顶盖、-25°俯仰摄像头 100% 零碰撞！
    _, cab_meta = ge.build_01_unibody_cabinet(cfg)
    m_face = ge.build_03_front_faceplate(cfg, cab_meta)
    m_lid = gt.build_turbo_02_lid(cfg)
    fp_center_z = cab_meta["fp_z0"] + cab_meta["fp_h"] / 2.0

    m_up_asm = m_up.translate((0.0, 0.0, 54.2))
    m_lid_asm = m_lid.translate((0.0, 0.0, 116.0))
    m_face_asm = m_face.rotate((90.0, 0.0, 0.0)).translate((0.0, cab_meta["slot_y_center"] + 1.3, fp_center_z))
    cam_down25 = ge.build_tilted_camera_ghost(cfg, cab_meta, -25.0)

    assert (m_low ^ m_up_asm).volume() < 1e-3, "01A 与 01B 组装干涉!"
    assert ((m_low + m_up_asm) ^ m_face_asm).volume() < 1e-3, "与 03 黑色前脸干涉!"
    assert (m_up_asm ^ m_lid_asm).volume() < 1e-3, "与 02 顶盖干涉!"
    assert ((m_low + m_up_asm + m_face_asm + m_lid_asm) ^ cam_down25).volume() < 1e-3, "与 -25° 摄像头干涉!"

    for fname, mf in [
        ("SPLIT_01A_LOWER_half.stl", m_low),
        ("SPLIT_01B_UPPER_half.stl", m_up),
    ]:
        tm = ge.manifold_to_trimesh(mf)
        fpath = out_dir / fname
        tm.export(str(fpath))
        loaded = trimesh.load(str(fpath))
        comps = loaded.split(only_watertight=False)
        assert len(comps) == 1, f"{fname} 连通块异常: {len(comps)}"
        assert abs(loaded.bounds[0][2]) < 1e-4

        # 逐层切片零孤岛验证
        z_max = float(loaded.bounds[1][2])
        prev_cs = None
        islands = 0
        for z in np.arange(0.2, z_max - 0.05, 0.4):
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
        assert islands == 0, f"{fname} 发现 {islands} 处半空孤岛!"

        vol_cm3 = loaded.volume / 1000.0
        ext = loaded.extents
        print(f"🚀 {fname:<26} | 尺寸: {ext[0]:5.1f}×{ext[1]:5.1f}×{ext[2]:4.1f}mm | 体积仅 {vol_cm3:4.1f} cm³ (~{vol_cm3*1.15:2.0f}g!) | 孤岛=0 | 水密={loaded.is_watertight}")


if __name__ == "__main__":
    main()
