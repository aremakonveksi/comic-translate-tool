"""Mesin terjemah: Gemini API (konteks adegan + glosarium + gaya santai) dengan cache & validasi."""
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlutil
import smart

ROOT = mlutil.ROOT
CFG = os.path.join(ROOT, "config")
CACHE_PATH = os.path.join(ROOT, "data", "cache_translate.json")
KEY_PATH = os.path.join(CFG, "api_key.txt")
BASE = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"

MODEL_CHAIN = ["gemini-3.6-flash", "gemini-3.8-flash", "gemini-3.7-flash",
               "gemini-3.5-flash", "gemini-flash-lite-latest", "gemini-3.1-flash-lite"]
PROMPT_VERSION = "id-comic-v10-satuan"
GARBLED_THR = 0.6

_cache = None


def api_key():
    k = os.environ.get("GEMINI_API_KEY", "").strip()
    if k:
        return k
    if os.path.exists(KEY_PATH):
        with open(KEY_PATH, encoding="utf-8") as f:
            return f.read().strip()
    return ""


def cache():
    global _cache
    if _cache is None:
        try:
            with open(CACHE_PATH, encoding="utf-8") as f:
                _cache = json.load(f)
        except Exception:
            _cache = {}
    return _cache


def save_cache():
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache(), f, ensure_ascii=False)
    os.replace(tmp, CACHE_PATH)


def glossary():
    try:
        with open(os.path.join(CFG, "glossary.json"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"terms": {}, "baku_to_santai": {}}


def style_guide():
    try:
        with open(os.path.join(CFG, "style_guide.md"), encoding="utf-8") as f:
            return f.read()
    except Exception:
        return "Gaya: santai natural seperti terjemahan komik resmi."


def _post(model, payload, timeout=180):
    req = urllib.request.Request(BASE.format(model), data=json.dumps(payload).encode(),
                                 headers={"x-goog-api-key": api_key(),
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _call_json(prompt, model_chain=None, temperature=0.3, retries=3):
    """Panggil Gemini dan paksa hasil JSON. Fallback lintas model saat 503/429."""
    key = api_key()
    if not key:
        raise RuntimeError("GEMINI_API_KEY / config/api_key.txt kosong")
    payload = {"contents": [{"parts": [{"text": prompt}]}],
               "generationConfig": {"temperature": temperature,
                                    "responseMimeType": "application/json"}}
    chain = model_chain or MODEL_CHAIN
    last = None
    for attempt in range(retries):
        for m in chain:
            try:
                d = _post(m, payload)
                txt = d["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(txt), m, d.get("usageMetadata", {})
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode()[:160]
                except Exception:
                    pass
                last = f"{m} HTTP {e.code} {body}"
                if e.code in (400, 401, 403, 404):
                    continue
                if e.code in (429, 503):
                    time.sleep(2.0 * (attempt + 1))
                    continue
            except Exception as e:
                last = f"{m} {type(e).__name__}: {str(e)[:120]}"
                continue
        time.sleep(2.5 * (attempt + 1))
    raise RuntimeError("semua model gagal: " + str(last))


def _prompt(items, ctx, garbled_ids=None):
    g = glossary()
    terms = g.get("terms", {})
    style = style_guide()
    lines = [f"- {it['id']}: {it['text']}" for it in items]
    warn = ""
    if garbled_ids:
        warn = ("\nCATATAN: nomor " + ", ".join(str(i) for i in sorted(garbled_ids))
                + " sumbernya rusak/salah baca (OCR). Rekonstruksi maksudnya dulu, "
                  "baru terjemahkan maknanya.\n")
    return f"""Kamu penerjemah komik/webtoon profesional Inggris -> Indonesia.

{style}

GLOSARIUM (wajib dipakai kalau istilahnya muncul):
{json.dumps(terms, ensure_ascii=False)}

KONTEKS CERITA:
{ctx or '(tidak ada)'}
{warn}
ATURAN:
1. Terjemahkan per nomor. Satu nomor = satu balon utuh, jadi hasilnya harus kalimat yang nyambung.
2. Gaya santai natural: "kamu/aku", "nggak", "udah", "gimana", "banget". DILARANG memakai "Anda", "apakah", "telah", "adalah", "tersebut", "merupakan".
3. Jangan menambah atau mengurangi makna. Jangan menjelaskan. Jangan menerjemahkan nama orang.
4. Kalau teks sumber berupa potongan (misal "IF YOU DON'T"), tetap buat jadi kalimat Indonesia yang wajar dan pendek.
5. Pertahankan tanda seru/tanya dan huruf kapital untuk teriakan.
6. Hasil HANYA JSON array objek: [{{"id":1,"text":"..."}}], urutan dan jumlah sama.
7. Penanda ⟦1⟧ ⟦2⟧ adalah NAMA tokoh/tempat yang sengaja disembunyikan. Salin penandanya
   PERSIS seperti aslinya (jangan diterjemah, jangan dihapus, jangan diubah bentuknya),
   dan susun kalimat Indonesia di sekitarnya.
8. Kalau sumbernya rusak/salah baca (huruf atau angka nyasar, kata terpotong), pahami dulu
   maksud kalimatnya dari konteks percakapan, baru terjemahkan maknanya dengan wajar.
9. Pakai kata Indonesia yang benar: jangan mengarang kata gabungan atau plesetan, dan
   jangan mengarang alamat web/angka yang tidak ada di sumber.
10. Register per tokoh harus konsisten sepanjang chapter: tokoh kasar memakai "lo/gue",
    tokoh lain "aku/kamu". Jangan mencampur dalam satu chapter.
11. SFX/onomatope WAJIB jadi bunyi Indonesia yang lazim (Pow -> DOR!, Thud -> BRAK!,
    Cough -> UHUK, Snicker -> CIKIKIK, Whack -> PLAK!, Pfft -> PRRHT), jangan dibiarkan
    bahasa Inggris dan jangan diduplikasi (jangan "COUGH UHUK").
12. Kalau sumber memuat ANGKA, hasil terjemahan wajib memuat angka yang sama dan utuh;
    jangan mengubah, memotong, atau menaruh karakter aneh di dalam angka.
15. Julukan/nama panggilan tokoh harus konsisten sepanjang chapter (jangan "si Gemuk"
    di satu balon lalu "Bontot" di balon lain). Jangan memotong kata di tanda hubung.
14. Angka wajib disertai satuan HANYA bila sumber menyebutkannya (won, USD, KRW) dan
    memakai pemisah ribuan Indonesia (titik: 1.075.300). DILARANG menambah nama mata
    uang/satuan yang tidak ada di sumber.
13. Kalimat pasif yang mengaburkan siapa pelaku (mis. korban berkata "MEREKA DIHAJAR")
    harus dibuat aktif sesuai konteks ("Mereka menghajarku").
16. Kapitalisasi: awali kalimat dengan huruf kapital, tulis nama tokoh bentuk lazim
    ("Gyuhwan", bukan "GYUHWAN"/"gyuhwan"), mata uang kapital ("USD", "KRW").
    JANGAN menulis kalimat utuh dengan HURUF KAPITAL SEMUA - itu hanya untuk teriakan
    pendek bertanda seru.
17. Satu istilah untuk satu hal sepanjang chapter: sebutan guru "Bu" (bukan "MS./MRS."),
    "dibully" (bukan "dibuli"), dan register tokoh tidak boleh berubah-ubah.
18. Jangan menerjemahkan serpihan yang bukan kalimat (potongan 2-3 huruf tanpa makna).
    Kalau sumber memang potongan, buat kalimat Indonesia terpendek yang wajar.
19. Pertahankan NIAT kalimat: pernyataan tetap pernyataan, pertanyaan tetap pertanyaan,
    perintah tetap perintah. Jangan membalik arah bicara. Contoh salah: sumber
    "HAVE SOMETHING TO SAY." (pernyataan: aku mau bilang sesuatu) diterjemahkan jadi
    pertanyaan "Ada yang mau diomongin?".
20. Jawaban pendek tanpa subjek diberi subjek yang jelas sesuai konteks, jangan
    menggantung. Contoh: sumber "BEING BULLIED." (jawaban atas "kenapa kamu di sini?")
    -> "Aku dibully." (bukan "Dibully.").

TEKS SUMBER:
{chr(10).join(lines)}"""


def _apply_glossary(text):
    g = glossary().get("baku_to_santai", {})
    for a, b in g.items():
        # Kunci yang berakhir tanda baca (mis. "ms.") tidak boleh memakai \b di
        # belakang: "\b" setelah titik tidak pernah cocok, sehingga "MS. KIM"
        # dulu lolos tanpa diterjemahkan (temuan reviewer hlm 34).
        kiri = r"(?<![A-Za-z])" if a[:1].isalpha() else ""
        kanan = r"\b" if a[-1:].isalnum() else ""
        text = re.sub(kiri + re.escape(a) + kanan, b, text, flags=re.I)
    return text


def _sfx_exact(text):
    """SFX/onomatopoeia yang seluruh unitnya persis satu istilah kamus.

    Jalur SFX dipisah dari kalimat: bunyi tidak diterjemahkan sebagai kalimat
    (dulu "GRIT" bisa jadi "GIGI GEMERTUK" salah ejaan). Kamus eksak menjaga
    ejaan dan bentuk kapital tetap konsisten di seluruh chapter.
    """
    key = re.sub(r"[^A-Za-z ]", " ", (text or "")).strip().lower()
    key = re.sub(r"\s+", " ", key)
    m = glossary().get("sfx_map", {})
    if key in m:
        return m[key]
    # Sampah OCR di depan SFX ("he GRIT" -> "GRIT"): buang token 1-2 huruf di
    # awal yang bukan kata, lalu cek lagi.
    parts = key.split()
    while len(parts) > 1 and len(parts[0]) <= 2 and " ".join(parts[1:]) in m:
        return m[" ".join(parts[1:])]
    # SFX salah-baca berat ("i PUC Kas" = "PUCK" + noise): cocokkan EKOR ke kamus
    # dengan kemiripan tinggi (>=0.75), hanya bila (a) ekor bukan kata Inggris
    # umum DAN (b) UNIT MEMANG SFX murni (tanpa kata umum apa pun). Syarat (b)
    # wajib: tanpa itu 'YOU ACHING FORA BEATING?' -> ekor 'beating' 0.727 ->
    # 'bang' salah petakan kalimat jadi SFX. Terukur: 'i PUC Kas' -> 'puc kas'
    # 0.727 -> PUCK.
    if len(parts) >= 2 and _sfx_murni(text):
        import difflib
        for ekor in (" ".join(parts[-2:]), parts[-1]):
            if len(ekor) < 3 or ekor in m:
                continue
            if smart.en_level(ekor) >= 2 or any(
                    smart.en_level(p) >= 2 and len(p) >= 3 for p in ekor.split()):
                continue
            best = max((difflib.SequenceMatcher(None, ekor, kk).ratio(), kk, v)
                       for kk, v in m.items())
            if best[0] >= 0.75 and len(best[2]) <= 8:
                return best[2]
    return None


def _ckey(src, fixed=None):
    """Kunci cache. Teks yang dibetulkan OCR diberi penanda sendiri supaya
    terjemahan lama dari teks rusak tidak terpakai ulang."""
    txt = (src or "").strip()
    if fixed is not None and fixed.strip() != txt:
        txt += "|ocr-fix"
    return hashlib.sha1(f"{PROMPT_VERSION}|{txt}".encode()).hexdigest()


_URL = re.compile(r"(?:www\.)?[a-z0-9-]{2,}\.(?:com|org|net|io|co|id|me|tv)\b", re.I)


def _new_urls(src, dst):
    """Domain di hasil terjemahan yang tidak ada di sumber = karangan model.

    Contoh nyata: sumber halaman peringatan terbaca rusak "WW W.UNLOID LLAL LINE",
    model menulis "KUNJUNGI WWW.UNLOID.COM" — alamat palsu yang tidak boleh masuk PDF.
    """
    s = (src or "").lower()
    return [u for u in _URL.findall((dst or "").lower()) if u not in s]


def _valid_pair(src, dst):
    if not dst or len(dst.strip()) < 1:
        return False
    if dst.strip().lower() == src.strip().lower():
        return False
    if len(dst) > max(30, len(src) * 3.2):
        return False
    if _new_urls(src, dst):
        return False
    return bool(re.search(r"[A-Za-z]", dst))


def _sfx_murni(text):
    """Unit ini SFX/onomatopoeia murni (bukan kalimat)?

    Pola terukur dari putaran 13: SFX bergaya yang salah-baca OCR ('CI.
    TRIGUBLE', '4 aaa', 'i PUC Kas') dikirim ke model sebagai KALIMAT dan
    diterjemahkan jadi teks karangan ('M-Masalah...', 'AAA!', 'Aku...') yang
    menimpa gambar. Ciri SFX murni: tanpa '?', tak ada kata Inggris umum
    (level>=2, kecuali onomatopoeia repetitif seperti AAA/PUHAHAHA).
    """
    if not text or "?" in text:
        return False
    toks = re.findall(r"[A-Za-z]{2,}", text)
    if not toks or len(toks) > 4:
        return False
    def repetitif(w):
        w0 = w.lower()
        return len(set(w0)) <= 2 and len(w0) >= 3
    if any(len(w) >= 3 and smart.en_level(w) >= 2 and not repetitif(w) for w in toks):
        return False
    return True


def _passthrough(text):
    """Hanya untuk yang memang tak punya kata Inggris sama sekali: nama, tawa, teriakan.

    Dipakai sebagai cadangan kalau model tidak mengembalikan hasil — bukan alasan
    melewati penerjemahan (HURRY/DISPOSED/BUMP itu kata Inggris, harus diterjemah).
    """
    if smart.garbled_likely(text, 0.6):
        return False
    toks = re.findall(r"[A-Za-z][A-Za-z'-]+", text)
    if not toks:
        return False
    # tawa/teriakan: per kata, dan hanya kalau kata itu bukan kata Inggris
    # ("REMEMBER" punya "emem" tapi jelas kata, bukan teriakan)
    for t in toks:
        if smart.en_level(t) >= 1:
            continue
        if re.search(r"(.{2,4})\1+", t.lower()):
            return True
    ros = smart.roster()

    def lvl(t):
        # "P-PLEASE" -> PLEASE, "N-NO" -> NO: bagian setelah tanda hubung ikut dinilai
        return max([smart.en_level(t)] + [smart.en_level(p) for p in t.split("-") if p])

    levels = [lvl(t) for t in toks]
    if any(v >= 2 for v in levels):
        return False                       # ada kata Inggris umum -> wajib diterjemahkan
    return any(v == 0 or t.upper() in ros for t, v in zip(toks, levels))


def _caps_ratio(s):
    letters = [c for c in s if c.isalpha()]
    return sum(c.isupper() for c in letters) / max(1, len(letters))


def _tidy_punct(t):
    """Rapikan tanda baca hasil model: "apa,,, kutu buku?!" -> "apa, kutu buku?!"."""
    if not t:
        return t
    t = re.sub(r",{2,}", ",", t)
    t = re.sub(r"([,!.?])\s*[,;]+", r"\1", t)     # "apa, ," / "kenapa?.." sisa
    t = re.sub(r"\s+([,!.?])", r"\1", t)
    t = re.sub(r"\.{4,}", "...", t)
    return re.sub(r"\s{2,}", " ", t).strip()


_TM = None


def _tm_list():
    """Terjemahan baku halaman peringatan WEBTOON (sama di semua judul)."""
    global _TM
    if _TM is None:
        _TM = glossary().get("tm_regex", [])
    return _TM


def _tm_override(src, dst):
    for pat, txt in _tm_list():
        if re.search(pat, src or "", re.I):
            return txt
    return dst


def _close_cut(src, dst):
    """Sumber terpotong di tengah kalimat dan hasil berhenti di kata sambung -> beri "…".

    Balon "AND YOU'D BETTER NOT INTERRUPT ME AGAIN **OR**" memang dipotong bingkai;
    menerjemahkannya jadi "... lagi atau" terasa menggantung, jadi tandai potongannya.
    """
    if not dst or re.search(r"[.!?…][\"']?$", (src or "").strip()):
        return dst
    if re.search(r"\b(atau|dan|tapi|tetapi|karena|kalau|yang|dengan|untuk|supaya)$",
                 dst.strip(), re.I):
        return dst.rstrip(" ,;") + "…"
    return dst


def _harmonize_case(src, dst):
    """Sumber dipenuhi HURUF BESAR: hasil jangan setengah kapital.

    Contoh rusak: "BIKIN nggak NYAMAN" / "JADI gimana KALAU". Kalau sumbernya
    kapital dan hasilnya campur, seragamkan ke kapital. Teks sumber biasa
    (kalimat normal) tidak diubah sama sekali.
    """
    if (_caps_ratio(src) >= 0.8 and _caps_ratio(dst) >= 0.5
            and any(c.islower() for c in dst)):
        return dst.upper()
    return dst


def _repair_prompt(rows, ctx):
    style = style_guide()
    body = []
    for r in rows:
        body.append(
            f"- id {r['id']} (alasan: {r['reason']})\n"
            f"  sumber Inggris: {r['src']}\n"
            f"  hasil sekarang: {r['dst'] or '(kosong)'}\n"
            f"  balon sebelumnya: {r['prev'] or '-'}\n"
            f"  balon sesudahnya: {r['next'] or '-'}")
    return f"""Kamu EDITOR terjemahan komik Indonesia yang teliti. Tugasmu mengoreksi hasil terjemahan.

{style}

KONTEKS CERITA:
{ctx or '(tidak ada)'}

ATURAN EDITOR:
1. Baca alur percakapan (balon sebelum & sesudah). Hasil harus nyambung dengan alur itu.
2. Kalau sumber Inggrisnya rusak/salah baca (huruf atau angka nyasar), pulihkan dulu maksud
   kalimatnya, baru tulis terjemahan yang benar. Jangan menerjemahkan huruf rusaknya.
3. Penanda ⟦1⟧ ⟦2⟧ adalah nama tokoh: WAJIB tetap ada di hasil dengan penanda yang sama.
4. Kalau hasil sekarang kosong, isi dengan terjemahan yang benar.
5. Gaya santai natural ("kamu/aku", "nggak", "udah"), bukan baku. Jangan pakai "Anda/apakah/telah".
6. Kalau hasil sekarang sudah benar, biarkan apa adanya (boleh dikembalikan sama).
7. Balas HANYA JSON array: [{{"id":1,"text":"..."}}] untuk semua id di bawah.
8. DILARANG mengarang kata gabungan/plesetan yang tidak ada (mis. "KUAPA-APAIN");
   pakai kata Indonesia yang benar. DILARANG mengarang alamat web atau angka.

DATA YANG DIKOREKSI:
{chr(10).join(body)}"""


def translate_items(items, ctx="", batch_size=40, log=None):
    """items: [{"id":int,"text":str}] -> {id: terjemahan}.

    Lapisan cerdas (ML) aktif di empat titik:
    1. deteksi & proteksi nama tokoh sebelum teks dikirim ke LLM,
    2. deteksi sumber rusak (OCR) -> LLM diminta merekonstruksi maknanya,
    3. nama dikembalikan utuh setelah terjemahan,
    4. audit alur percakapan -> unit bermasalah dikoreksi lewat pass editor.
    """
    log = log or (lambda *a: None)
    c = cache()
    plan, out, todo = {}, {}, []
    # nama kanon (roster) dilindungi lebih dulu supaya tidak ikut "dibetulkan"
    # sebagai kata rusak; sesudah itu kata salah-baca OCR dibetulkan, baru nama
    # chapter ini dideteksi dari teks yang sudah bersih.
    fixed = [smart.repair_ocr(it["text"], smart.roster()) for it in items]
    rep = sum(1 for a, it in zip(fixed, items) if a != it["text"])
    if rep:
        log(f"  [engine] {rep} unit dibetulkan dari salah-baca OCR sebelum diterjemah")
    names = smart.find_names(fixed)
    if names:
        log(f"  [engine] nama terlindungi ({len(names)}): {', '.join(sorted(names)[:10])}")
    src_of = {it["id"]: fixed[n] for n, it in enumerate(items)}
    # SFX yang ada di kamus eksak tidak perlu dikirim ke model: langsung pakai
    # bentuk bakunya (ejaan & kapital konsisten, tanpa risiko diubah jadi kalimat).
    sfx_hit = 0
    for it in items:
        s = _sfx_exact(src_of[it["id"]])
        if s:
            out[it["id"]] = s
            sfx_hit += 1
    if sfx_hit:
        log(f"  [engine] {sfx_hit} SFX memakai kamus eksak")
    # SFX murni yang TIDAK ada di kamus: dibiarkan apa adanya, JANGAN dikirim ke
    # model sebagai kalimat (putaran 13: 'CI. TRIGUBLE' -> 'M-Masalah...',
    # '4 aaa' -> 'AAA!', 'i PUC Kas' -> 'Aku...' = teks karangan menimpa gambar).
    # KECUALI pola panggilan orang dalam SATU kata (huruf besar-kecil selang-
    # seling seperti 'wiS. KIiVi...' = 'MS. KIM...'): itu kalimat, tetap dikirim
    # ke model. Sampah antar-token ('i PUC Kas': 'i' kecil tersisip dari OCR)
    # tidak memenuhi syarat ini karena campurannya di token BERBEDA, bukan
    # di dalam satu kata - dan sfx_exact menanganinya via buang-token-depan.
    sfx_pure = 0
    for it in items:
        if it["id"] in out:
            continue
        s = src_of[it["id"]]
        if _sfx_murni(s) and not any(re.search(r"[a-z][A-Z]", w)
                                     for w in re.findall(r"[A-Za-z]+", s)):
            out[it["id"]] = s.strip()
            sfx_pure += 1
    if sfx_pure:
        log(f"  [engine] {sfx_pure} SFX murni di luar kamus dibiarkan asli "
            f"(tidak dikirim ke model)")
    for it in items:
        if it["id"] in out:
            continue
        masked, mapping = smart.protect(src_of[it["id"]], names)
        garbled = smart.garbled_likely(src_of[it["id"]], GARBLED_THR)
        plan[it["id"]] = {"masked": masked, "map": mapping, "garbled": garbled}
        k = _ckey(it["text"], src_of[it["id"]])
        hit = c.get(k)
        if hit and _valid_pair(src_of[it["id"]], hit):
            out[it["id"]] = hit
        else:
            todo.append(it)

    def _send(chunk, temp=0.3):
        ids = [it["id"] for it in chunk]
        gids = [i for i in ids if plan[i]["garbled"]]
        payload = [{"id": it["id"], "text": plan[it["id"]]["masked"]} for it in chunk]
        return _call_json(_prompt(payload, ctx, gids), temperature=temp)

    def _store(i, raw):
        return smart.restore(_apply_glossary(raw), plan.get(i, {}).get("map", {}))

    for i in range(0, len(todo), batch_size):
        chunk = todo[i:i + batch_size]
        try:
            data, model, usage = _send(chunk)
        except Exception as e:
            log(f"  [engine] batch gagal: {str(e)[:140]}")
            continue
        got = {}
        if isinstance(data, dict):
            data = data.get("hasil") or data.get("results") or data.get("items") or []
        for row in data if isinstance(data, list) else []:
            try:
                got[int(row.get("id"))] = str(row.get("text", "")).strip()
            except Exception:
                continue
        for it in chunk:
            dst = _store(it["id"], got.get(it["id"], ""))
            if _valid_pair(src_of[it["id"]], dst):
                out[it["id"]] = dst
                k = _ckey(it["text"], src_of[it["id"]])
                c[k] = dst
        log(f"  [engine] {len(chunk)} balon via {model} "
            f"(tok {usage.get('totalTokenCount','?')}) "
            f"ok={len([1 for it in chunk if it['id'] in out])}")
        time.sleep(0.6)

    # putaran kedua: id yang dilewatkan model (biasanya karena batch penuh) dicoba lagi
    proxy = {}           # jawaban yang ditolak _valid_pair, disimpan untuk cadangan
    miss = [it for it in todo if it["id"] not in out]
    if miss:
        log(f"  [engine] {len(miss)} unit terlewat, coba ulang")
        for i in range(0, len(miss), 10):
            part = miss[i:i + 10]
            try:
                data, model, _ = _send(part)
            except Exception as e:
                log(f"  [engine] ulang gagal: {str(e)[:100]}")
                continue
            rows = data if isinstance(data, list) else (
                data.get("hasil") or data.get("results") or data.get("items") or []
                if isinstance(data, dict) else [])
            for row in rows:
                try:
                    i2 = int(row.get("id"))
                    s = _store(i2, str(row.get("text", "")).strip())
                except Exception:
                    continue
                for it in part:
                    if it["id"] == i2 and _valid_pair(src_of[i2], s):
                        out[i2] = s
                        k = _ckey(it["text"], src_of[it["id"]])
                        c[k] = s
                    elif it["id"] == i2 and s:
                        proxy[i2] = s
            log(f"  [engine] ulang {len(part)} unit ok="
                f"{len([1 for it in part if it['id'] in out])}")
            time.sleep(0.4)

    # cadangan terakhir: unit kosong yang memang tak punya kata Inggris (nama/tawa/teriakan)
    pt = 0
    for it in items:
        if it["id"] not in out and _passthrough(src_of[it["id"]]):
            out[it["id"]] = src_of[it["id"]].strip()
            pt += 1
    if pt:
        log(f"  [engine] {pt} unit nama/teriakan dibiarkan apa adanya")

    # cadangan terakhir 2: model menulis kata yang sama persis karena memang kata
    # serapan/onomatopoeia (MONSTER!, BEEP BEEP BEEP). Itu terjemahan yang benar,
    # bukan kegagalan; tanpa ini balonnya kosong padahal teksnya sudah tepat.
    echo = []
    for it in items:
        if it["id"] in out or it["id"] not in proxy:
            continue
        s = proxy[it["id"]].strip()
        src = it["text"].strip()
        toks = re.findall(r"[A-Za-z][A-Za-z'-]*", src)
        if s.lower() != src.lower() or not toks or len(toks) > 4:
            continue
        if not any(ch.isupper() for ch in src) and len(toks) > 1:
            continue
        if len(s) > max(24, len(src) * 2):
            continue
        out[it["id"]] = s
        echo.append(src)
    if echo:
        log(f"  [engine] {len(echo)} unit kata serapan/onomatopoeia ditulis apa adanya: "
            f"{', '.join(echo[:5])}")

    # perbaikan gaya: terjemahan yang masih baku diterjemahkan ulang sekali
    rs = mlutil.load_model("register_clf")
    if rs:
        # sasaran: yang benar-benar masih memakai penanda baku (bukan sekadar skor rendah),
        # supaya hasil yang sudah enak tidak dirusak oleh tulis-ulang yang tidak perlu.
        cand = []
        for it in items:
            if it["id"] not in out:
                continue
            txt = out[it["id"]]
            nb, _ = mlutil.marker_counts(txt)
            p = float(mlutil.predict_logreg(rs, [mlutil.text_features(txt)])[0])
            if nb > 0 or p < 0.35:
                cand.append(it)
        if cand:
            log(f"  [engine] {len(cand)} hasil masih baku, perbaiki semua")
            for i in range(0, len(cand), 20):
                part = cand[i:i + 20]
                masked, maps = [], {}
                for it in part:
                    m, mp = smart.protect(out[it["id"]], names)
                    masked.append({"id": it["id"], "text": m})
                    maps[it["id"]] = mp
                try:
                    data, model, _ = _call_json(
                        _prompt(masked, ctx + "\nIni hasil terjemahan yang masih terlalu baku. "
                                               "Tulis ulang lebih santai.")
                        .replace("Inggris -> Indonesia", "Indonesia -> Indonesia (perhalus gaya)"),
                        temperature=0.5)
                    for row in data if isinstance(data, list) else []:
                        try:
                            i2 = int(row.get("id"))
                            s = str(row.get("text", "")).strip()
                            if s:
                                out[i2] = smart.restore(_apply_glossary(s), maps.get(i2, {}))
                        except Exception:
                            pass
                except Exception as e:
                    log(f"  [engine] perbaikan gaya gagal: {str(e)[:100]}")
                time.sleep(0.5)

    # ------------------------------------------------- angka wajib utuh
    # Temuan reviewer: "*ABOUT 1,000 USD" jadi "*Sekitar 700 USD". Model tidak boleh
    # menyesuaikan angka dengan konteks - angka sumber wajib muncul apa adanya.
    def _nums(t):
        return [n for n in re.findall(r"\d[\d.,]*", t or "")
                if len(re.sub(r"\D", "", n)) >= 3]

    def _angka_hilang(s, d):
        # Dibandingkan hanya digitnya: "1,000" dan "1.000" sama-sama sah (pemisah
        # ribuan Inggris vs Indonesia); yang dilarang adalah angkanya berubah.
        punya = {re.sub(r"\D", "", n) for n in _nums(d or "")}
        return [n for n in _nums(s) if re.sub(r"\D", "", n) not in punya]

    bad = [it for it in items
           if it["id"] in out and _angka_hilang(src_of[it["id"]], out[it["id"]])]
    if bad:
        log(f"  [engine] {len(bad)} unit angkanya berubah/hilang, dikoreksi")
        for it in bad:
            src = src_of[it["id"]]
            want = ", ".join(_nums(src))
            try:
                data, model, _ = _call_json(
                    "Terjemahkan satu kalimat komik Inggris -> Indonesia, gaya santai.\n"
                    f"Angka berikut WAJIB muncul PERSIS di hasil: {want}. Jangan dihitung "
                    "ulang, jangan dibulatkan, jangan diganti mata uang/satuan.\n"
                    f"SUMBER: {plan[it['id']]['masked']}\n"
                    'Balas HANYA JSON array: [{"id":1,"text":"..."}]',
                    temperature=0.1)
                for row in data if isinstance(data, list) else []:
                    s = str(row.get("text", "")).strip()
                    if s and not _angka_hilang(src, s):
                        out[it["id"]] = smart.restore(
                            _apply_glossary(s), plan[it["id"]]["map"])
            except Exception as e:
                log(f"  [engine] koreksi angka gagal: {str(e)[:100]}")
            time.sleep(0.3)

    # ------------------------------------------------- bocor sampah OCR ke dalam hasil
    # Kasus nyata: sumber mentah "YOU GOTA PROBLEM, DORK?" dibetulkan jadi "YOU GOT A
    # PROBLEM, DORK?", tapi model menulis ulang "GOTA" ke kalimat Indonesia. Kata yang
    # hanya ada di sumber MENTAH (hilang setelah dibetulkan) = sampah salah-baca, jadi
    # tidak boleh muncul di hasil sama sekali.
    by_id_src = {it["id"]: it["text"] for it in items}

    def _junk_tokens(i):
        raw = set(w.upper() for w in re.findall(r"[A-Za-z]{3,}", by_id_src.get(i, "")))
        clean = set(w.upper() for w in re.findall(r"[A-Za-z]{3,}", src_of.get(i, "")))
        return {w for w in raw - clean if w not in names}

    leaks = {}
    for it in items:
        i = it["id"]
        if i not in out:
            continue
        junk = _junk_tokens(i)
        if not junk:
            continue
        bad = [w for w in re.findall(r"[A-Za-z]{3,}", out[i]) if w.upper() in junk]
        if bad:
            leaks[i] = (junk, bad)
            c.pop(_ckey(by_id_src[i], src_of[i]), None)   # buang cache lama yang bocor
    if leaks:
        log(f"  [engine] {len(leaks)} unit memuat sampah salah-baca di hasil, tulis ulang")
        part = [it for it in items if it["id"] in leaks]
        masked, maps = [], {}
        for it in part:
            m, mp = smart.protect(src_of[it["id"]], names)
            masked.append({"id": it["id"], "text": m})
            maps[it["id"]] = mp
        try:
            data, model, _ = _call_json(
                _prompt(masked, ctx + "\nHasil sebelumnya keliru memuat kata sampah hasil "
                                       "salah-baca OCR. Tulis ulang bersih tanpa kata itu."),
                temperature=0.2)
        except Exception as e:
            log(f"  [engine] tulis ulang gagal: {str(e)[:100]}")
            data = []
        for row in data if isinstance(data, list) else []:
            try:
                i2 = int(row.get("id"))
                s = str(row.get("text", "")).strip()
            except Exception:
                continue
            if not s or i2 not in leaks or not _valid_pair(src_of[i2], s):
                continue
            junk = leaks[i2][0]
            if any(w.upper() in junk for w in re.findall(r"[A-Za-z]{3,}", s)):
                # model mengulang kata sampah: buang kata itu, rapikan spasi/tanda baca
                s = re.sub(r"\b(?:" + "|".join(re.escape(w) for w in junk) + r")\b", "",
                           s, flags=re.I)
                s = re.sub(r"\s{2,}", " ", s)
                s = re.sub(r"\s+([,!.?])", r"\1", s).strip(" ,;")
            s = smart.restore(_apply_glossary(s), maps.get(i2, {}))
            if s and _valid_pair(src_of[i2], s):
                out[i2] = s
                c[_ckey(by_id_src[i2], src_of[i2])] = s
        log(f"  [engine] tulis ulang {len(part)} unit -> {len(leaks)} dicek")

    # ------------------------------------------------------------- audit alur cerita
    # Diulang maksimal 2 putaran: hasil koreksi putaran pertama masih bisa cacat
    # (mis. "Mau ngomong sesuatu." = subjek hilang) dan dulu hanya diperiksa sekali
    # sehingga unit yang gagal diperbaiki tetap lolos ke PDF.
    by_id = {it["id"]: it for it in items}
    order = [it["id"] for it in items]
    pos = {i: n for n, i in enumerate(order)}
    for rnd in range(2):
        issues = smart.review_units(items, out, names)
        if not issues:
            break
        log(f"  [engine] audit putaran {rnd + 1}: {len(issues)} unit perlu dikoreksi "
            f"({', '.join(sorted({i['reason'].split(':')[0] for i in issues}))})")
        for i in range(0, len(issues), 8):
            part = issues[i:i + 8]
            rows = []
            for iss in part:
                it = by_id[iss["id"]]
                n = pos[iss["id"]]
                prev = out.get(order[n - 1], "") if n > 0 else ""
                nxt = out.get(order[n + 1], "") if n + 1 < len(order) else ""
                masked_src, mp_src = smart.protect(src_of[it["id"]], names)
                plan.setdefault(iss["id"], {})["repair_map"] = mp_src
                rows.append({"id": iss["id"], "reason": iss["reason"],
                             "src": masked_src, "dst": out.get(iss["id"], ""),
                             "prev": prev, "next": nxt})
            try:
                data, model, _ = _call_json(_repair_prompt(rows, ctx), temperature=0.35)
            except Exception as e:
                log(f"  [engine] koreksi gagal: {str(e)[:100]}")
                continue
            fixed = 0
            for row in data if isinstance(data, list) else []:
                try:
                    i2 = int(row.get("id"))
                    s = str(row.get("text", "")).strip()
                except Exception:
                    continue
                if not s or i2 not in by_id:
                    continue
                s = smart.restore(_apply_glossary(s), plan.get(i2, {}).get("repair_map", {}))
                if _valid_pair(src_of[i2], s) or _passthrough(src_of[i2]):
                    if s != out.get(i2):
                        fixed += 1
                    out[i2] = s
            log(f"  [engine] koreksi {len(part)} unit -> {fixed} diperbaiki via {model}")
            time.sleep(0.5)

    if todo or leaks:
        save_cache()
    for i2, s in list(out.items()):
        src = src_of.get(i2, "")
        out[i2] = _tm_override(src, _harmonize_case(src, _close_cut(src, _tidy_punct(s))))
    return out
