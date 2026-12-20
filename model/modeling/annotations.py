"""Hand-reviewed locations and display strings, independent of model predictions."""
from pathlib import Path

from dataset import read_image


# Coordinates refer to review sheets with 760x315 cells. The conversion below
# stores all evaluated coordinates in the original image's pixels.
# real records: sheet cell, class, chart box, reviewed text centers and roles.
REAL = {
    "kr_basic_research": (0, "bar", (22,81,453,311), "100,162,17,907;153,148,20,014;206,145,20,501;261,141,21,179;315,127,23,357;366,101,27,362;421,91,29,102;46,99,30,000,tick;46,162,20,000,tick;46,225,10,000,tick;59,289,0,tick"),
    "kr_ev": (1, "bar", (787,45,1051,241), "816,105,16.3;911,118,14.7;1008,60,22.1~24x12"),
    "kr_hometown_tax": (2, "bar", (20,364,208,554), "45,469,650억;63,519,151억;105,448,879억;124,516,207억;164,377,1515억;184,490,352억;165,452,72%,growth;184,521,70%,growth"),
    "kr_injury_death": (3, "bar", (786,405,1022,544), "811,433,128;866,418,138;929,421,137;989,453,113"),
    "kr_parental_pie": (5, "pie", (920,676,1134,891), "854,788,76,768명~57x15;973,778,42%,pie_percent~38x23;1073,781,58%,pie_percent~43x23;1215,788,107,559명~60x15"),
    "kr_sme_export": (6, "bar", (25,1046,302,1187), "50,1065,1155;107,1065,1145;166,1071,1097;222,1068,1110;280,1056,1200"),
    "namu03_gyeonggi_fix": (8, "bar", (30,56,187,155), "96,88,36.0%;136,89,34.7%"),
    "namu03_gyeonggi_orig": (9, "bar", (803,70,939,156), "836,73,36.0%;902,119,34.7%"),
    "namu03_sejong_fix": (10, "bar", (31,373,186,470), "98,399,41.3%;136,400,40.6%"),
    "namu03_sejong_orig": (11, "bar", (797,375,929,469), "830,379,41.3%;896,433,40.6%"),
    "namu03_seoul_fix": (12, "bar", (31,689,185,780), "91,722,34.9%;132,706,48.7%"),
    "namu03_seoul_orig": (13, "bar", (805,694,942,782), "840,721,34.9%;902,699,48.7%"),
    "namu04_sbs_export": (14, "bar", (78,1055,339,1214), "131,1073,26.7%~32x13;268,1141,26.3%~32x14"),
    "namu05_3d_pie": (15, "pie", (785,1047,1052,1180), ""),
    "namu06_holiday": (16, "bar", (15,45,365,253), ""),
    "namu08_jtbc": (17, "bar", (808,69,1067,187), "837,86,33;885,103,22;922,146,9;969,146,9;1001,141,5;1043,150,2"),
    "namu09_excel_fix": (18, "bar", (17,380,266,605), "54,401,35.2;94,492,17.4;132,520,12;172,533,9.5;212,542,7.7;251,554,5.3"),
    "namu09_sbs_orig": (19, "skip", (), ""),  # Composited comparison with a clipped chart at left.
    "namu10_line_trunc": (20, "negative", (), ""),
    "namu12_kinder": (21, "bar", (845,764,1050,884), "877,827,9,810;949,816,10,395;1019,772,10,896"),
    "namu12_pension": (22, "bar", (78,1057,306,1189), "121,1121,20만원~28x12;178,1111,25만원~28x12;247,1081,30만원~27x13"),
    "namu13_yonhaptv": (23, "bar", (864,1007,1184,1165), "889,1029,43;935,1061,19;980,1104,7;1026,1108,5;1070,1111,4;1114,1112,3;1158,1102,19"),
    "namu14_ytn2020": (24, "bar", (18,91,454,253), "92,144,37.8;115,150,33.7;157,181,31.0;181,176,32.8;224,218,5.7;246,210,7.1;286,220,4.6;308,217,4.3;346,221,3.9;369,218,4.2;407,198,13.8;430,194,14.2"),
    "namu15_dailian_line": (25, "negative", (), ""),
    "namu16_ytn2022": (26, "bar", (32,417,489,580), "115,444,39.1~17x12;205,450,26.0~17x12;293,540,3.1;383,520,10.6~18x12;475,544,0.6"),
    "namu18_excel_line": (27, "negative", (), ""),
    "kr_parcel": (4, "skip", (), ""),  # Mixed line and bar, two axes.
    "kr_sme_mid_export": (7, "skip", (), ""),
}

VAL = {
    "bar_00042": (0, "60,117,18.9;151,93,21.7;244,123,18.1;334,101,20.7"),
    "bar_00043": (1, "845,171,52.1;932,119,78.1;1019,86,94.6;1105,79,98.5"),
    "bar_00052": (2, "83,438,17.9;205,452,16;326,408,21.3;22,592,0,tick;22,551,5,tick;22,509,10,tick;22,468,15,tick;22,426,20,tick;22,385,25,tick"),
    "bar_00120": (3, "844,399,3;966,529,0.9;1089,529,0.9"),
    "bar_00129": (4, "51,880,0.7;139,772,2.8;225,864,1;310,775,2.7"),
    "bar_00133": (5, "868,812,73.6;1033,746,129.6;1196,784,97.4"),
    "bar_00147": (6, "66,1104,1,201;198,1100,1,253;328,1038,1,826"),
    "bar_00169": (7, "853,1143,9,179;924,1132,10,732;993,1063,20,163;1063,1043,22,593"),
    "pie_01610": (8, "156,61,2.0%;217,129,27.1%;142,220,70.9%"),
    "pie_01632": (9, "879,180,54.1%;994,162,44.4%;972,281,1.5%"),
    "pie_01643": (10, "157,399,2.1%;216,458,27.8%;151,542,70.1%"),
    "pie_01647": (11, "902,531,70.1%;988,465,29.2%;1045,527,0.7%"),
    "pie_01653": (12, "131,749,62.6%;27,832,1.7%;118,852,35.7%"),
    "pie_01656": (13, "884,777,43.8%;991,826,54.6%;875,898,1.6%"),
    "pie_01680": (14, "197,1061,13.8%;257,1037,0.4%;157,1173,85.8%"),
    "pie_01685": (15, "828,1156,69.8%;933,1075,28.1%;983,1144,2.1%"),
}


def row_transform(cell, width, height):
    row, col = divmod(cell % 8, 2)
    scale = min(1, 735 / width, 281 / height)
    origin_x, origin_y = 10 + 760 * col, 31 + 315 * row

    def transform(box):
        a, b, c, d = box
        return (max(0, min(width, round((a-origin_x)/scale))), max(0, min(height, round((b-origin_y)/scale))),
                max(0, min(width, round((c-origin_x)/scale))), max(0, min(height, round((d-origin_y)/scale))))
    return transform


def text_locations(source, transform, kind, real):
    result = []
    for item in source.split(";") if source else ():
        sx, sy, shown = item.split(",", 2)
        shown, separator, extent = shown.partition("~")
        role = "pie_percent" if kind == "pie" and shown.endswith("%") else "bar_value"
        for explicit in ("pie_percent", "growth", "tick"):
            if shown.endswith("," + explicit):
                shown, role = shown.rsplit(",", 1)
        x, y = int(sx), int(sy)
        radius = max(8, len(shown) * (3.3 if real else 2.85))
        height = 11 if len(shown) >= 6 and real else (9 if real else 8)
        if separator:
            radius, height = map(int, extent.split("x"))
        box = transform((x-radius,y-height,x+radius,y+height))
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError(f"잘못된 검수 좌표 {item}")
        result.append(dict(text=shown, box=box, role=role, unit="%" if role in {"growth", "pie_percent"} or shown.endswith("%") else ""))
    return result


def real_annotations(data):
    paths = {path.stem: path for path in (data / "실제그래프").glob("*.png")}
    if paths.keys() != REAL.keys():
        raise ValueError(f"실제 이미지에 필요한 검수 목록이 바뀌었습니다. {sorted(paths.keys() ^ REAL.keys())}")
    result = []
    for image_id, (cell, kind, chart_box, source) in REAL.items():
        path = paths[image_id]
        height, width = read_image(path).shape[:2]
        transform = row_transform(cell, width, height)
        box = transform(chart_box) if chart_box else None
        # Shared ROI of the verified graph includes labels and units. The detector
        # target for pies remains the disk, even when the OCR ROI is wider.
        roi = (0, 0, width, height) if kind == "pie" else (transform((72,1011,342,1218)) if image_id == "namu04_sbs_export" else box)
        truth = text_locations(source, transform, kind, real=True)
        result.append(dict(id=image_id, image=str(path), chart=kind, boxes=[box] if box else [],
                           roi=roi, tokens=truth, full_review=image_id == "kr_parental_pie"))
    return result


def val_annotations(rows):
    result = []
    for row in rows:
        if row["id"] not in VAL or row["new_split"] != "val":
            continue
        cell, source = VAL[row["id"]]
        width, height = row["width"], row["height"]
        transform = row_transform(cell,width,height)
        truth = text_locations(source, transform, row["chart"], real=False)
        result.append(dict(**row, roi=(0,0,width,height), tokens=truth, full_review=row["chart"] == "pie"))
    return sorted(result, key=lambda row: row["id"])
