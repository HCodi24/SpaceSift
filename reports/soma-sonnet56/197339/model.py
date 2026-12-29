"""Bàn cơ khí kiểu Louis XVI, mặt giữa bật lên thành giá đọc.
Đơn vị mm, Z hướng lên, mặt trước hướng -Y. Kích thước là giả định từ một ảnh.
"""
import math

import cadquery as cq

# ---------------- THAM SỐ (giả định) ----------------
W, D, H = 1130.0, 680.0, 740.0      # mặt bàn: rộng, sâu, cao
TOP_T = 28.0                        # dày mặt bàn
CANT = 32.0                         # vát góc mặt bàn
NECK = 12.0                         # khe lõm dưới mặt bàn
APRON_H = 100.0                     # cao diềm
INSET = 30.0                        # diềm thụt vào so với mép mặt
LEG_TOP, LEG_BOT = 58.0, 32.0       # tiết diện chân
FLAP_W, FLAP_L, FLAP_T = 470.0, 450.0, 22.0
FLAP_ANGLE = 55.0                   # góc dựng giá đọc so với mặt bàn
BREAK_W, BREAK_D = 490.0, 14.0      # phần giữa nhô ra phía trước

Z_TOP0 = H - TOP_T
Z_AP1 = Z_TOP0 - NECK
Z_AP0 = Z_AP1 - APRON_H
AW, AD = W - 2 * INSET, D - 2 * INSET
OPEN_W, OPEN_D = FLAP_W + 8, FLAP_L + 8
OPEN_Y0 = -D / 2 + 85               # mép trước ô mở (bản lề)

MAHOGANY = (0.29, 0.10, 0.06)
TULIP = (0.66, 0.36, 0.13)
DARKWOOD = (0.20, 0.08, 0.05)
GILT = (0.83, 0.65, 0.24)
BAIZE = (0.05, 0.22, 0.19)
EBONY = (0.07, 0.09, 0.07)
STEEL = (0.40, 0.40, 0.42)

parts = []   # (tên, hình, màu)


def add(name, shape, color):
    parts.append((name, shape, color))


def box(x0, x1, y0, y1, z0, z1):
    return cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, cq.Vector(x0, y0, z0))


def comp(shapes):
    return cq.Compound.makeCompound(shapes)


# ---------------- MẶT BÀN ----------------
def outline(grow=0.0):
    w, d, c, b = W / 2 + grow, D / 2 + grow, CANT, BREAK_W / 2
    yb = -d - BREAK_D
    return [(-w + c, -d), (-b - 12, -d), (-b, yb), (b, yb), (b + 12, -d),
            (w - c, -d), (w, -d + c), (w, d - c), (w - c, d),
            (-w + c, d), (-w, d - c), (-w, -d + c)]


def slab(pts, z0, z1):
    return cq.Workplane("XY").workplane(offset=z0).polyline(pts).close().extrude(z1 - z0).val()


opening = box(-OPEN_W / 2, OPEN_W / 2, OPEN_Y0, OPEN_Y0 + OPEN_D, Z_AP0, H + 20)
add("Mat_ban/Van_mat", slab(outline(-6), Z_TOP0, H).cut(opening), MAHOGANY)
add("Mat_ban/Nep_dong", slab(outline(0), H - 16, H - 4).cut(slab(outline(-6), H - 30, H + 10)), GILT)
add("Mat_ban/Gioang_duoi", slab(outline(-4), Z_TOP0, Z_TOP0 + 6).cut(slab(outline(-6), Z_TOP0 - 5, H)), DARKWOOD)


def lattice(cx, cy, w, h, z, pitch=52.0):
    """Hoa văn khảm lưới chữ thập, cắt gọn trong khung w x h."""
    clip = box(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2, z - 1, z + 2)
    motifs = []
    nx, ny = int(w / pitch) + 2, int(h / pitch) + 2
    for i in range(-nx, nx + 1):
        for j in range(-ny, ny + 1):
            x = cx + (i + 0.5 * (j % 2)) * pitch
            y = cy + j * pitch / 2
            if abs(x - cx) > w / 2 + pitch / 3 or abs(y - cy) > h / 2 + pitch / 3:
                continue
            a = box(x - 17, x + 17, y - 6, y + 6, z, z + 0.8)
            b = box(x - 6, x + 6, y - 17, y + 17, z, z + 0.8)
            m = a.fuse(b).rotate(cq.Vector(x, y, 0), cq.Vector(x, y, 1), 45)
            motifs.extend(m.intersect(clip).Solids())
    return comp(motifs)


def frame(cx, cy, w, h, t, z0, z1):
    return box(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2, z0, z1).cut(
        box(cx - w / 2 + t, cx + w / 2 - t, cy - h / 2 + t, cy + h / 2 - t, z0 - 1, z1 + 1))


side_cx = (OPEN_W / 2 + W / 2) / 2
PW, PH = 240.0, 235.0
for sx, side in ((-1, "trai"), (1, "phai")):
    for sy, pos in ((-1, "truoc"), (1, "sau")):
        cx, cy = sx * side_cx, sy * 140
        key = f"{side}_{pos}"
        add(f"Kham/Nen_{key}", box(cx - PW / 2, cx + PW / 2, cy - PH / 2, cy + PH / 2, H, H + 0.6), TULIP)
        add(f"Kham/Hoa_van_{key}", lattice(cx, cy, PW - 16, PH - 16, H + 0.6), DARKWOOD)
        add(f"Kham/Vien_{key}", frame(cx, cy, PW + 14, PH + 14, 7, H, H + 1.6), DARKWOOD)

# ---------------- GIÁ ĐỌC BẬT LÊN ----------------
hinge = cq.Vector(0, OPEN_Y0 + 6, H)


def tilt(s):
    return s.rotate(hinge, hinge + cq.Vector(1, 0, 0), FLAP_ANGLE)


fy0, fy1 = hinge.y, hinge.y + FLAP_L
fcy = (fy0 + fy1) / 2
add("Gia_doc/Van", tilt(box(-FLAP_W / 2, FLAP_W / 2, fy0, fy1, H, H + FLAP_T)), MAHOGANY)
zf = H + FLAP_T
add("Gia_doc/Nen_kham", tilt(box(-FLAP_W / 2 + 34, FLAP_W / 2 - 34, fy0 + 34, fy1 - 34, zf, zf + 0.6)), TULIP)
add("Gia_doc/Hoa_van", tilt(lattice(0, fcy, FLAP_W - 80, FLAP_L - 80, zf + 0.6)), DARKWOOD)
add("Gia_doc/Vien_kham", tilt(frame(0, fcy, FLAP_W - 54, FLAP_L - 54, 8, zf, zf + 2)), DARKWOOD)
add("Gia_doc/Go_vien", tilt(frame(0, fcy, FLAP_W, FLAP_L, 14, zf, zf + 5)), MAHOGANY)

# Thanh chống phía sau (bị khuất, giả định)
a = math.radians(FLAP_ANGLE)
top_pt = cq.Vector(0, hinge.y + 0.65 * FLAP_L * math.cos(a), H + 0.65 * FLAP_L * math.sin(a))
foot = cq.Vector(0, OPEN_Y0 + OPEN_D - 40, H - 60)
for sx, side in ((-1, "trai"), (1, "phai")):
    p0 = cq.Vector(sx * 190, foot.y, foot.z)
    p1 = cq.Vector(sx * 190, top_pt.y, top_pt.z)
    v = p1 - p0
    add(f"Gia_doc/Thanh_chong_{side}", cq.Solid.makeCylinder(6, v.Length, p0, v.normalized()), STEEL)

# ---------------- LÒNG HỘC LÓT NỈ ----------------
x0, x1, y0, y1 = -OPEN_W / 2, OPEN_W / 2, OPEN_Y0, OPEN_Y0 + OPEN_D
zb = H - 85
lining = box(x0 - 6, x1 + 6, y0 - 6, y1 + 6, zb - 8, H - 3).cut(box(x0, x1, y0, y1, zb, H + 5))
add("Hoc/Long_ni", lining, BAIZE)

# ---------------- DIỀM ----------------
ring = box(-AW / 2, AW / 2, -AD / 2, AD / 2, Z_AP0, Z_AP1).cut(
    box(-AW / 2 + 24, AW / 2 - 24, -AD / 2 + 24, AD / 2 - 24, Z_AP0 - 1, Z_AP1 + 1))
add("Diem/Khung", ring, MAHOGANY)
neck = box(-AW / 2 + 10, AW / 2 - 10, -AD / 2 + 10, AD / 2 - 10, Z_AP1, Z_TOP0).cut(opening)
add("Diem/Co_lom", neck, DARKWOOD)

# Ngăn giữa nhô ra phía trước
DW = 470.0
add("Diem/Mat_ngan_giua", box(-DW / 2, DW / 2, -AD / 2 - BREAK_D, -AD / 2, Z_AP0 + 12, Z_AP1), MAHOGANY)


def scroll_band(length, height, depth=4.0):
    """Dải cuộn lá mạ vàng, dựng trong mặt XZ, mặt ngoài hướng -Y, tâm tại gốc."""
    n = max(1, round(length / (height * 0.82)))
    step = length / n
    r = min(step, height) / 2 - 3
    out = []
    for i in range(n):
        x = -length / 2 + step * (i + 0.5)
        s = 1 if i % 2 else -1
        pl = cq.Plane(origin=(x, 0, s * 3), xDir=(1, 0, 0), normal=(0, -1, 0))
        out.append(cq.Workplane(pl).circle(r).circle(r - 5).extrude(depth).val())
        out.append(cq.Workplane(pl).center(s * 4, 0).circle(r * 0.35).extrude(depth + 2).val())
    return comp(out)


def place(shape, side, u, z):
    """Đưa chi tiết từ mặt XZ (mặt -Y) lên mặt ngoài của diềm ở phía `side`."""
    if side == "truoc":
        return shape.translate((u, -AD / 2, z))
    if side == "sau":
        return shape.rotate((0, 0, 0), (0, 0, 1), 180).translate((u, AD / 2, z))
    ang = 90 if side == "phai" else -90
    x = AW / 2 if side == "phai" else -AW / 2
    return shape.rotate((0, 0, 0), (0, 0, 1), ang).translate((x, u, z))


zc = (Z_AP0 + Z_AP1) / 2
# mặt trước ngăn giữa
panel = box(-DW / 2 + 22, DW / 2 - 22, -3, 0, -30, 30)
add("Trang_tri/Nen_ngan_giua", place(panel, "truoc", 0, zc + 4).translate((0, -BREAK_D, 0)), EBONY)
add("Trang_tri/Hoa_ngan_giua", place(scroll_band(DW - 56, 56, 7), "truoc", 0, zc + 4).translate((0, -BREAK_D - 3, 0)), GILT)


def band_panel(name, side, u, length):
    add(f"Trang_tri/Nen_{name}", place(box(-length / 2, length / 2, -2, 0, -30, 30), side, u, zc + 4), EBONY)
    add(f"Trang_tri/Cuon_la_{name}", place(scroll_band(length - 8, 58), side, u, zc + 4).translate(
        {"truoc": (0, -2, 0), "sau": (0, 2, 0), "trai": (-2, 0, 0), "phai": (2, 0, 0)}[side]), GILT)
    add(f"Trang_tri/Khung_{name}", place(
        box(-length / 2 - 6, length / 2 + 6, -5, 0, -36, 36).cut(box(-length / 2, length / 2, -9, 2, -30, 30)),
        side, u, zc + 4), GILT)


front_len = (AW - 2 * LEG_TOP - DW) / 2 - 24
for sx, side in ((-1, "trai"), (1, "phai")):
    band_panel(f"truoc_{side}", "truoc", sx * (DW / 2 + 12 + front_len / 2), front_len)
band_panel("sau", "sau", 0, AW - 2 * LEG_TOP - 30)
band_panel("dau_trai", "trai", 0, AD - 2 * LEG_TOP - 30)
end_len = (AD - 2 * LEG_TOP - 270) / 2 - 16
for s, pos in ((-1, "truoc"), (1, "sau")):
    band_panel(f"dau_phai_{pos}", "phai", s * (135 + 8 + end_len / 2), end_len)

# ---------------- PHÙ ĐIÊU VÀ TAY QUAY ĐẦU PHẢI ----------------
mx = AW / 2
shield = (cq.Workplane("YZ").workplane(offset=mx)
          .polyline([(-135, Z_AP1), (135, Z_AP1), (128, Z_AP0 + 25), (95, Z_AP0 - 8), (40, Z_AP0 + 2),
                     (0, Z_AP0 - 28), (-40, Z_AP0 + 2), (-95, Z_AP0 - 8), (-128, Z_AP0 + 25)])
          .close().extrude(10).val())
add("Phu_dieu/Nen", shield, GILT)
leaves = []
for k, (ry, rz) in enumerate([(0, 0), (34, 10), (66, -6), (100, 8), (48, -30), (20, 30), (82, 28), (112, -20)]):
    for s in ((1,) if ry == 0 else (1, -1)):
        rad = 24 if k == 0 else 15
        p = cq.Vector(mx + 8, s * ry, zc - 2 + rz)
        leaves.append(cq.Solid.makeSphere(rad, p, angleDegrees1=-90, angleDegrees2=90, angleDegrees3=360))
add("Phu_dieu/Hoa_la", comp([l.cut(box(mx - 60, mx + 8, -200, 200, 400, 800)) for l in leaves]), GILT)

hz = zc - 25
add("Tay_quay/Truc", cq.Solid.makeCylinder(9, 45, cq.Vector(mx + 8, 0, hz), cq.Vector(1, 0, 0)), GILT)
add("Tay_quay/Can", cq.Solid.makeCylinder(8, 90, cq.Vector(mx + 50, 0, hz + 4), cq.Vector(0, 0, -1)), GILT)
add("Tay_quay/Num", cq.Solid.makeCylinder(20, 34, cq.Vector(mx + 45, 0, hz - 90), cq.Vector(1, 0, 0)), GILT)

# ---------------- CHÂN ----------------


def frustum(x, y, z0, z1, s0, s1):
    w0 = cq.Wire.makePolygon([cq.Vector(x + i * s0 / 2, y + j * s0 / 2, z0)
                              for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], close=True)
    w1 = cq.Wire.makePolygon([cq.Vector(x + i * s1 / 2, y + j * s1 / 2, z1)
                              for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], close=True)
    return cq.Solid.makeLoft([w0, w1], True)


Z_LEG = Z_AP0 - 18
for sx, lx in ((-1, "trai"), (1, "phai")):
    for sy, ly in ((-1, "truoc"), (1, "sau")):
        x, y = sx * (AW / 2 - LEG_TOP / 2 + 4), sy * (AD / 2 - LEG_TOP / 2 + 4)
        g = f"Chan_{ly}_{lx}"
        h2 = LEG_TOP / 2
        add(f"{g}/Khoi_dau", box(x - h2, x + h2, y - h2, y + h2, Z_AP0, Z_AP1), MAHOGANY)
        add(f"{g}/Co_chan", box(x - h2 + 4, x + h2 - 4, y - h2 + 4, y + h2 - 4, Z_LEG, Z_AP0), MAHOGANY)
        add(f"{g}/Than", frustum(x, y, 70, Z_LEG, LEG_BOT, LEG_TOP - 8), MAHOGANY)
        add(f"{g}/Dai_co", box(x - h2 - 5, x + h2 + 5, y - h2 - 5, y + h2 + 5, Z_AP0 - 8, Z_AP0 + 4), GILT)
        add(f"{g}/Giay_dong", comp([
            frustum(x, y, 0, 18, 26, 32), frustum(x, y, 18, 62, 36, 42),
            frustum(x, y, 62, 80, LEG_BOT + 10, LEG_BOT + 2)]), GILT)
        # hoa văn trên khối đầu chân
        add(f"{g}/Hoa_thi", comp([
            cq.Solid.makeSphere(13, cq.Vector(x, y + sy * (h2 - 5), zc), angleDegrees1=-90,
                                angleDegrees3=360, angleDegrees2=90),
            cq.Solid.makeSphere(13, cq.Vector(x + sx * (h2 - 5), y, zc), angleDegrees1=-90,
                                angleDegrees3=360, angleDegrees2=90)]), GILT)
        # chuỗi hạt chạy dọc hai cạnh ngoài của chân
        beads = []
        z = 88.0
        while z < Z_LEG - 8:
            s = LEG_BOT + (LEG_TOP - 8 - LEG_BOT) * (z - 70) / (Z_LEG - 70)
            for dx, dy in ((sx, sy), (-sx, sy), (sx, -sy)):
                beads.append(cq.Solid.makeSphere(3.6, cq.Vector(x + dx * s / 2, y + dy * s / 2, z),
                                                 angleDegrees1=-90, angleDegrees2=90, angleDegrees3=360))
            z += 13
        add(f"{g}/Chuoi_hat", comp(beads), GILT)

# ---------------- XUẤT ----------------
assy = cq.Assembly(name="Ban_co_khi")
groups = {}
for name, shape, color in parts:
    group, leaf = name.split("/")
    if group not in groups:
        groups[group] = cq.Assembly(name=group)
    groups[group].add(cq.Workplane().newObject([shape]), name=f"{group}_{leaf}", color=cq.Color(*color))
for g in groups.values():
    assy.add(g)
result = assy
