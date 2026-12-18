import csv, json, re, sys, datetime, pathlib

scratch = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
out.mkdir(exist_ok=True)

MONTHS = {m: i + 1 for i, m in enumerate(
    "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split())}
ARBUZ_URL = "https://play.google.com/store/apps/details?id=kz.arbuz.arbuzkz"
SELLERS = [r"ИП\s+Ибраев", r"ИП\s+Каусар", r"Senshi\s+Magan", r"\"Дом уюта\""]
TODAY = datetime.date.today().isoformat()


def iso_ru(s):  # e.g. "30 August 2025" in Russian
    d, m, y = s.replace(" г.", "").split()
    return f"{y}-{MONTHS[m]:02d}-{int(d):02d}"


def iso_dot(s):  # "14.01.2025"
    d, m, y = s.split(".")
    return f"{y}-{m}-{d}"


def clean(t):
    t = re.sub(r"https?://\S+|www\.\S+", "[URL]", t)
    t = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]", t)
    t = re.sub(r"@[\w.]+", "[USER]", t)
    t = re.sub(r"(?:\+7|8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}", "[PHONE]", t)
    t = re.sub(r"\b\d{6,}\b", "[NUM]", t)
    for s in SELLERS:
        t = re.sub(s, "[SELLER]", t)
    return t.strip()


rows = []
for d, t in json.loads((scratch / "arbuz.json").read_text()):
    rows.append(("arbuz_gplay", iso_ru(d), clean(t), ARBUZ_URL))
for url, items in json.loads((scratch / "kaspi.json").read_text()).items():
    for d, t in items:
        rows.append(("kaspi", iso_dot(d), clean(t), url))

KK_MONTHS = {m: i + 1 for i, m in enumerate(
    "қаңтар ақпан наурыз сәуір мамыр маусым шілде тамыз қыркүйек қазан қараша желтоқсан".split())}
SRC = {"com.qazpost.app": "gplay_qazpost", "kz.post": "gplay_postkz", "com.aitan.inexport": "gplay_janapost",
       "com.wildberries.ru": "gplay_wb", "ru.ozon.app.android": "gplay_ozon", "kz.kaspi.mobile": "gplay_kaspi"}
kkp = scratch / "kk_gplay.json"
if kkp.exists():
    for app, items in json.loads(kkp.read_text()).items():
        for d, t in items:
            y, _, day, mon = d.split()
            rows.append((SRC[app], f"{y}-{KK_MONTHS[mon]:02d}-{int(day):02d}", clean(t),
                         f"https://play.google.com/store/apps/details?id={app}"))

kx = scratch / "kaspi_extra.json"
if kx.exists():
    for url, items in json.loads(kx.read_text()).items():
        for d, t in items:
            rows.append(("kaspi", iso_dot(d), clean(t), url))

seen, public, private = set(), [], []
for src, date, text, url in rows:
    key = re.sub(r"\W+", " ", text.lower()).strip()
    if key in seen:
        continue
    seen.add(key)
    cid = str(len(public) + 1)
    public.append([cid, text, src, url, date, TODAY])
    private.append([cid, url])

with open(out / "raw_complaints.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f, quoting=csv.QUOTE_ALL)
    w.writerow(["id", "text", "source", "url", "post_date", "collected_on"])
    w.writerows(public)
with open(out / "sources_private.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f, quoting=csv.QUOTE_ALL)
    w.writerow(["id", "url"])
    w.writerows(private)

kk = re.compile(r"[әғқңөұүһіӘҒҚҢӨҰҮҺІ]")
by_src = {}
for r in public:
    by_src[r[2]] = by_src.get(r[2], 0) + 1
print("total", len(public), by_src, "with kazakh letters:", sum(bool(kk.search(r[1])) for r in public))

