import pandas as pd
import requests
import warnings
from io import StringIO
import time
import numpy as np
from scipy.stats import poisson
from datetime import datetime, timedelta, timezone
import json
import os

# --- GOOGLE COLAB & DRIVE BAĞLANTISI ---
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
    DRIVE_KLASOR = "/content/drive/MyDrive/FutbolBotLoglari"
    if not os.path.exists(DRIVE_KLASOR):
        os.makedirs(DRIVE_KLASOR)
    LOG_DOSYASI = os.path.join(DRIVE_KLASOR, "tahmin_gecmisi.json")
    print("📁 Google Drive log klasörü aktif: ", LOG_DOSYASI)
except Exception:
    DRIVE_KLASOR = "."
    LOG_DOSYASI = "tahmin_gecmisi.json"
    print("💻 Yerel log dosyası kullanılıyor.")

warnings.filterwarnings("ignore")
requests.packages.urllib3.disable_warnings()

# --- AYARLAR ---
TSI_OFFSET = 3
simdi_tsi = datetime.now(timezone.utc) + timedelta(hours=TSI_OFFSET)
bugun = simdi_tsi.strftime("%d/%m/%Y")
bugun_ay_str = simdi_tsi.strftime('%Y-%m')

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "8576351478:AAHMUvbzKOBN81Gkgb-vtaHfqASSpudyMGU")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "-5187649576")

GOL6_MIN_OLASILIK = 0.22
GOL6_MAX_ADET = 10

# İsteğe bağlı manuel maç listesi (TSİ saatine göre):
# Örn: [{"HomeTeam": "Arsenal", "AwayTeam": "Chelsea", "Time": "18:00", "Div": "E0"}]
MANUEL_MACLAR = []

BIG_TEAMS = [
    'Real Madrid', 'Barcelona', 'Bayern Munich', 'Man City', 'Liverpool', 'Arsenal',
    'Inter', 'Juventus', 'Milan', 'Napoli', 'Paris SG', 'Benfica', 'Porto', 'Sporting CP',
    'Galatasaray', 'Fenerbahce', 'Besiktas', 'Trabzonspor', 'Ajax', 'PSV', 'Dortmund', 'Leverkusen'
]

LIG_CARPANLARI = {
    'E0': 1.12,
    'N1': 1.15,
    'D1': 1.16,
    'SP1': 1.16,
    'I1': 1.14,
    'F1': 1.12,
    'P1': 1.12,
    'T1': 1.06,
    'E1': 0.85
}

LIG_GOL_ESIKLERI = {
    'E0': (0.65, 0.38),
    'N1': (0.58, 0.42),
}

ZAYIF_LIGLER = {"SP2", "I1", "B1", "F1"}

LIG_CARPANLARI.update({
    "SP2": 0.96,
    "I1": 0.94,
    "B1": 0.92,
    "F1": 0.90,
})

LIG_DIFF_ESIKLERI = {
    "SP2": (20.0, 42.0),
    "I1": (20.0, 42.0),
    "B1": (22.0, 45.0),
    "F1": (22.0, 45.0),
}

LIG_GOL_ESIKLERI.update({
    "SP2": (0.62, 0.40),
    "I1": (0.63, 0.40),
    "B1": (0.62, 0.41),
    "F1": (0.62, 0.41),
})

# --- YARDIMCI FONKSİYONLAR ---
def gecerli_lig_mi(deger):
    if deger is None or pd.isna(deger):
        return False
    s = str(deger).strip()
    return bool(s) and s.lower() not in ['nan', 'none', 'null', 'nat', 'bilinmiyor']


def saat_anahtari(saat_str):
    try:
        dt = datetime.strptime(str(saat_str).strip(), "%H:%M")
        return (0, dt.hour * 60 + dt.minute)
    except Exception:
        return (1, 9999)


def takim_son_ligi_bul(db, takim, referans_tarih=None):
    if 'Div' not in db.columns:
        return None
    maclar = db[(db['HomeTeam'] == takim) | (db['AwayTeam'] == takim)]
    if referans_tarih is not None and not pd.isna(referans_tarih):
        maclar = maclar[maclar['Date'].dt.date <= referans_tarih.date()]
    maclar = maclar.dropna(subset=['Div'])
    if maclar.empty:
        return None
    son_lig = str(maclar.iloc[-1]['Div']).strip()
    return son_lig if gecerli_lig_mi(son_lig) else None


def mac_ligini_tespit_et(row, db, ev, dep, referans_tarih=None):
    if isinstance(row, dict) and gecerli_lig_mi(row.get('Div')):
        return str(row.get('Div')).strip()

    ev_lig = takim_son_ligi_bul(db, ev, referans_tarih)
    dep_lig = takim_son_ligi_bul(db, dep, referans_tarih)

    if ev_lig and dep_lig and ev_lig == dep_lig:
        return ev_lig
    if ev_lig:
        return ev_lig
    if dep_lig:
        return dep_lig

    return "Bilinmiyor"


def bir_gol_fark_var_mi(tahmin_skor, gercek_skor):
    try:
        t_parts = str(tahmin_skor).strip().split('-')
        g_parts = str(gercek_skor).strip().split('-')
        if len(t_parts) != 2 or len(g_parts) != 2:
            return False
        t_e, t_d = int(t_parts[0]), int(t_parts[1])
        g_e, g_d = int(g_parts[0]), int(g_parts[1])
        if (t_e, t_d) == (g_e, g_d):
            return False
        fark_e = abs(t_e - g_e)
        fark_d = abs(t_d - g_d)
        toplam_fark = abs((t_e + t_d) - (g_e + g_d))
        return fark_e <= 1 and fark_d <= 1 and toplam_fark <= 1
    except Exception:
        return False


def guven_seviyesi_belirle(abs_diff, final_ust_skor, final_kg_skor):
    if abs_diff >= 35 or final_ust_skor >= 0.68 or final_kg_skor >= 0.68:
        return "🟢 [YÜKSEK GÜVEN]"
    if abs_diff >= 15 or final_ust_skor >= 0.55 or final_kg_skor >= 0.55:
        return "🟡 [ORTA GÜVEN]"
    return "🔴 [RİSKLİ]"


def lig_ortalamasi_hesapla(df, lig_kodu):
    if not gecerli_lig_mi(lig_kodu):
        return 1.3
    lig_verileri = df[(df['Div'] == lig_kodu) & (df['Sezon'].isin(['2425', '2526', '2627']))]
    if lig_verileri.empty:
        return 1.3
    toplam_mac = len(lig_verileri)
    toplam_gol = lig_verileri['FTHG'].sum() + lig_verileri['FTAG'].sum()
    return (toplam_gol / toplam_mac) / 2


def altmis_gol_olasilik(ev_l, dep_l):
    lam = min(float(ev_l) + float(dep_l), 6.5)
    if lam <= 0:
        return 0.0
    p_5_ve_alt = sum(poisson.pmf(i, lam) for i in range(6))
    prob = max(0.0, 1.0 - p_5_ve_alt)
    return min(prob, 0.45)


def gol_araligi_belirle(beklenen_gol):
    if beklenen_gol < 1.5:
        return "0-1 Gol"
    if beklenen_gol < 3.5:
        return "2-3 Gol"
    if beklenen_gol < 5.5:
        return "4-5 Gol"
    return "6+ Gol"


def dinamik_big_team_bonus(takim, seri):
    if takim not in BIG_TEAMS:
        return 0
    if seri.startswith("GG"):
        return 10
    elif seri.startswith("G"):
        return 6
    elif seri.startswith("B"):
        return 3
    return 0


def seri_puani_hesapla(seri):
    if not seri or seri == "Veri Yok":
        return 1.0
    if "GGGGG" in seri:
        return 1.5
    yenilmezlik = 0
    for h in seri:
        if h in ['G', 'B']:
            yenilmezlik += 1
        else:
            break
    return 1.25 if yenilmezlik >= 5 else 1.0


def get_ppg(df, takim, mode='genel'):
    if mode == 'genel':
        temp = df[(df['HomeTeam'] == takim) | (df['AwayTeam'] == takim)]
    elif mode == 'Home':
        temp = df[df['HomeTeam'] == takim]
    else:
        temp = df[df['AwayTeam'] == takim]

    if temp.empty:
        return 0.0

    puan = sum(
        3 if (r['HomeTeam'] == takim and r['FTR'] == 'H') or (r['AwayTeam'] == takim and r['FTR'] == 'A')
        else (1 if r['FTR'] == 'D' else 0)
        for _, r in temp.iterrows()
    )
    return puan / len(temp)


def savunma_verimliligi(df, takim, saha='H'):
    maclar = df[df['HomeTeam' if saha == 'H' else 'AwayTeam'] == takim].tail(5)
    if maclar.empty:
        return 1.0
    yenen_ort = maclar['FTAG' if saha == 'H' else 'FTHG'].mean()
    return max(0.7, yenen_ort / 1.3) if not np.isnan(yenen_ort) else 1.0


def ilk_yari_savunma_verimliligi(df, takim, saha='H'):
    hedef_sutun = 'HTAG' if saha == 'H' else 'HTHG'
    filtre_sutun = 'HomeTeam' if saha == 'H' else 'AwayTeam'

    maclar = df[(df[filtre_sutun] == takim) & (df['Sezon'] == '2627')].tail(8)
    if maclar.empty or hedef_sutun not in maclar.columns:
        return 1.0

    yenen_iy_gol_ort = maclar[hedef_sutun].mean()
    if np.isnan(yenen_iy_gol_ort):
        return 1.0

    return max(0.7, yenen_iy_gol_ort / 0.55)


def ikinci_yari_savunma_verimliligi(df, takim, saha='H'):
    ft_sutun = 'FTAG' if saha == 'H' else 'FTHG'
    ht_sutun = 'HTAG' if saha == 'H' else 'HTHG'
    filtre_sutun = 'HomeTeam' if saha == 'H' else 'AwayTeam'

    maclar = df[(df[filtre_sutun] == takim) & (df['Sezon'].isin(['2526', '2627']))].tail(8)
    if maclar.empty or ft_sutun not in maclar.columns or ht_sutun not in maclar.columns:
        return 1.0

    gecerli = maclar.dropna(subset=[ft_sutun, ht_sutun])
    if gecerli.empty:
        return 1.0

    yenen_iy2_gol = (gecerli[ft_sutun] - gecerli[ht_sutun]).clip(lower=0)
    yenen_iy2_ort = yenen_iy2_gol.mean()
    if np.isnan(yenen_iy2_ort):
        return 1.0

    return min(1.35, max(0.70, yenen_iy2_ort / 0.72))


def seri_bul(df, takim):
    if 'Date' in df.columns:
        df = df.sort_values('Date')
    maclar = df[(df['HomeTeam'] == takim) | (df['AwayTeam'] == takim)].tail(5)
    if maclar.empty:
        return "Veri Yok"
    seri_list = []
    for _, r in maclar.iterrows():
        if (r['HomeTeam'] == takim and r['FTR'] == 'H') or (r['AwayTeam'] == takim and r['FTR'] == 'A'):
            seri_list.append("G")
        elif r['FTR'] == 'D':
            seri_list.append("B")
        else:
            seri_list.append("M")
    return "".join(seri_list[::-1])


# --- LOGLAMA VE ANALİTİK FONKSİYONLARI ---
def tahminleri_kaydet(bugun_tahminleri):
    veri = []
    if os.path.exists(LOG_DOSYASI):
        try:
            with open(LOG_DOSYASI, 'r', encoding='utf-8') as f:
                veri = json.load(f)
        except Exception:
            veri = []

    mevcut_anahtarlar = {f"{x.get('tarih')}_{x.get('ev')}_{x.get('dep')}" for x in veri}
    for item in bugun_tahminleri:
        if not gecerli_lig_mi(item.get('lig')):
            item['lig'] = "Bilinmiyor"
        anahtar = f"{item['tarih']}_{item['ev']}_{item['dep']}"
        if anahtar not in mevcut_anahtarlar:
            veri.append(item)
            mevcut_anahtarlar.add(anahtar)

    with open(LOG_DOSYASI, 'w', encoding='utf-8') as f:
        json.dump(veri, f, ensure_ascii=False, indent=4)


def gecmis_uclu_sonuclarini_guncelle(db):
    if not os.path.exists(LOG_DOSYASI):
        return "📊 Henüz log kaydı bulunmuyor."
    try:
        with open(LOG_DOSYASI, 'r', encoding='utf-8') as f:
            kayitlar = json.load(f)
    except Exception:
        return "Log dosyası okunamadı."

    guncellendi = False
    for k in kayitlar:
        ev, dep = k['ev'], k['dep']
        kayit_tarihi = pd.to_datetime(k.get('tarih'), format='%d/%m/%Y', errors='coerce')

        if pd.isna(kayit_tarihi):
            mac_bulundu = db[(db['HomeTeam'] == ev) & (db['AwayTeam'] == dep)]
        else:
            mac_bulundu = db[
                (db['HomeTeam'] == ev) &
                (db['AwayTeam'] == dep) &
                (db['Date'].dt.date >= (kayit_tarihi.date() - timedelta(days=1))) &
                (db['Date'].dt.date <= (kayit_tarihi.date() + timedelta(days=2)))
            ]

        if not gecerli_lig_mi(k.get('lig')):
            bulunan_lig = None
            if not mac_bulundu.empty and 'Div' in mac_bulundu.columns:
                div_val = mac_bulundu.iloc[-1]['Div']
                if gecerli_lig_mi(div_val):
                    bulunan_lig = str(div_val).strip()
            if not bulunan_lig:
                bulunan_lig = mac_ligini_tespit_et({}, db, ev, dep, kayit_tarihi if not pd.isna(kayit_tarihi) else None)
            if bulunan_lig and bulunan_lig != k.get('lig'):
                k['lig'] = bulunan_lig
                guncellendi = True

        if k.get('sonuc_kontrol_edildi', False):
            if k.get('gercek_skor') and k.get('skor_tahmini'):
                if 'skor_tuttu' not in k:
                    k['skor_tuttu'] = (str(k.get('skor_tahmini')).strip() == str(k.get('gercek_skor')).strip())
                    guncellendi = True
                if 'bir_gol_farkli_skor' not in k:
                    k['bir_gol_farkli_skor'] = bir_gol_fark_var_mi(k.get('skor_tahmini'), k.get('gercek_skor'))
                    guncellendi = True
            if k.get('gercek_iy_skor') and k.get('iy_skor_tahmini') and 'iy_skor_tuttu' not in k:
                k['iy_skor_tuttu'] = (str(k.get('iy_skor_tahmini')).strip() == str(k.get('gercek_iy_skor')).strip())
                guncellendi = True
            continue

        if not mac_bulundu.empty:
            son_mac = mac_bulundu.iloc[-1]
            if not pd.isna(son_mac['FTR']):
                fthg, ftag = int(son_mac['FTHG']), int(son_mac['FTAG'])
                gercek_skor_str = f"{fthg}-{ftag}"
                k['gercek_skor'] = gercek_skor_str
                if 'Div' in son_mac and gecerli_lig_mi(son_mac['Div']):
                    k['lig'] = str(son_mac['Div']).strip()

                if k.get('skor_tahmini'):
                    k['skor_tuttu'] = (str(k.get('skor_tahmini')).strip() == gercek_skor_str)
                    k['bir_gol_farkli_skor'] = bir_gol_fark_var_mi(k.get('skor_tahmini'), gercek_skor_str)

                if 'HTHG' in son_mac and 'HTAG' in son_mac and not pd.isna(son_mac['HTHG']) and not pd.isna(son_mac['HTAG']):
                    hthg, htag = int(son_mac['HTHG']), int(son_mac['HTAG'])
                    gercek_iy_str = f"{hthg}-{htag}"
                    k['gercek_iy_skor'] = gercek_iy_str
                    if k.get('iy_skor_tahmini'):
                        k['iy_skor_tuttu'] = (str(k.get('iy_skor_tahmini')).strip() == gercek_iy_str)

                tahmin = k['tahmin']
                tuttu = False
                if "2.5 ÜST" in tahmin and (fthg + ftag) >= 3:
                    tuttu = True
                elif "2.5 ALT" in tahmin and (fthg + ftag) < 3:
                    tuttu = True
                elif "KG VAR" in tahmin and fthg > 0 and ftag > 0:
                    tuttu = True
                elif "KG YOK" in tahmin and not (fthg > 0 and ftag > 0):
                    tuttu = True
                elif "MS 1" in tahmin and son_mac['FTR'] == 'H':
                    tuttu = True
                elif "MS 2" in tahmin and son_mac['FTR'] == 'A':
                    tuttu = True
                elif "MS 0" in tahmin and son_mac['FTR'] == 'D':
                    tuttu = True
                elif ("ÇŞ 1X" in tahmin or "10ç" in tahmin) and fthg >= ftag:
                    tuttu = True
                elif ("ÇŞ X2" in tahmin or "02ç" in tahmin) and ftag >= fthg:
                    tuttu = True

                k['tuttu'] = tuttu
                k['sonuc_kontrol_edildi'] = True
                guncellendi = True

    if guncellendi:
        with open(LOG_DOSYASI, 'w', encoding='utf-8') as f:
            json.dump(kayitlar, f, ensure_ascii=False, indent=4)

    kontrol_edilenler = [x for x in kayitlar if x.get('sonuc_kontrol_edildi', False)]
    if not kontrol_edilenler:
        return "📊 Sonuçlanan maç logu yok."
    basarili = sum(1 for x in kontrol_edilenler if x.get('tuttu', False))
    oran = round((basarili / len(kontrol_edilenler)) * 100, 1)
    return f"📈 **GENEL BAŞARI:** %{oran} ({basarili}/{len(kontrol_edilenler)} Maç)"


def skor_tahmini_basari_analizi():
    if not os.path.exists(LOG_DOSYASI):
        return "🎲 **SKOR TAHMİNİ BAŞARISI:** Henüz kayıt yok."
    try:
        with open(LOG_DOSYASI, 'r', encoding='utf-8') as f:
            kayitlar = json.load(f)
    except Exception:
        return "Log dosyası okunamadı."

    skor_kontrollu = [
        x for x in kayitlar
        if x.get('sonuc_kontrol_edildi', False) and x.get('skor_tahmini') and x.get('gercek_skor')
    ]
    if not skor_kontrollu:
        return "🎲 **SKOR TAHMİNİ BAŞARISI:** Henüz sonuçlanan skor tahmini yok."

    tutan_skor = sum(
        1 for x in skor_kontrollu
        if x.get('skor_tuttu', str(x.get('skor_tahmini')).strip() == str(x.get('gercek_skor')).strip())
    )
    bir_gol_kacan = sum(
        1 for x in skor_kontrollu
        if x.get('bir_gol_farkli_skor', bir_gol_fark_var_mi(x.get('skor_tahmini'), x.get('gercek_skor')))
    )
    oran = round((tutan_skor / len(skor_kontrollu)) * 100, 1)
    bir_gol_oran = round((bir_gol_kacan / len(skor_kontrollu)) * 100, 1)
    ikon = "🟢" if oran >= 20 else ("🟡" if oran >= 10 else "🔴")
    return (
        f"{ikon} **SKOR TAHMİNİ BAŞARISI:** %{oran} ({tutan_skor}/{len(skor_kontrollu)} Birebir Skor)\n"
        f"🎯 **1 GOLLE KAÇAN SKOR:** %{bir_gol_oran} ({bir_gol_kacan}/{len(skor_kontrollu)} Maç)"
    )


def ilk_yari_skoru_basari_analizi():
    if not os.path.exists(LOG_DOSYASI):
        return "⏱️ **İLK YARI SKORU BAŞARISI:** Henüz kayıt yok."
    try:
        with open(LOG_DOSYASI, 'r', encoding='utf-8') as f:
            kayitlar = json.load(f)
    except Exception:
        return "Log dosyası okunamadı."

    iy_kontrollu = [
        x for x in kayitlar
        if x.get('sonuc_kontrol_edildi', False) and x.get('iy_skor_tahmini') and x.get('gercek_iy_skor')
    ]
    if not iy_kontrollu:
        return "⏱️ **İLK YARI SKORU BAŞARISI:** Henüz sonuçlanan İY skoru yok."

    tutan_iy = sum(
        1 for x in iy_kontrollu
        if x.get('iy_skor_tuttu', str(x.get('iy_skor_tahmini')).strip() == str(x.get('gercek_iy_skor')).strip())
    )
    oran = round((tutan_iy / len(iy_kontrollu)) * 100, 1)
    ikon = "🟢" if oran >= 25 else ("🟡" if oran >= 15 else "🔴")
    return f"{ikon} **İLK YARI SKORU BAŞARISI:** %{oran} ({tutan_iy}/{len(iy_kontrollu)} Birebir İY)"


def aylik_lig_basari_analizi():
    if not os.path.exists(LOG_DOSYASI):
        return "🏆 **AYLIK LİG ANALİZİ:** Henüz log kaydı bulunmuyor."
    try:
        with open(LOG_DOSYASI, 'r', encoding='utf-8') as f:
            kayitlar = json.load(f)
    except Exception:
        return "Log dosyası okunamadı."

    kontrol_edilenler = [x for x in kayitlar if x.get('sonuc_kontrol_edildi', False) and 'lig' in x and 'ay' in x]
    if not kontrol_edilenler:
        return "🏆 **AYLIK LİG ANALİZİ:** Henüz sonuçlanan maç bulunmuyor."

    aylik_ligler = {}
    for k in kontrol_edilenler:
        if k['ay'] == bugun_ay_str:
            lig = str(k.get('lig', '')).strip()
            if not gecerli_lig_mi(lig):
                lig = "Bilinmiyor"
            tuttu = k.get('tuttu', False)
            if lig not in aylik_ligler:
                aylik_ligler[lig] = {'toplam': 0, 'basarili': 0}
            aylik_ligler[lig]['toplam'] += 1
            if tuttu:
                aylik_ligler[lig]['basarili'] += 1

    if not aylik_ligler:
        return f"🏆 **{bugun_ay_str} AYLIK LİG ANALİZİ:** Bu aya ait maç yok."

    sonuc_listesi = []
    for lig, veri in aylik_ligler.items():
        oran = (veri['basarili'] / veri['toplam']) * 100 if veri['toplam'] > 0 else 0
        sonuc_listesi.append((lig, oran, veri['basarili'], veri['toplam']))

    sonuc_listesi.sort(key=lambda x: x[1], reverse=True)

    rapor = f"🏆 **{bugun_ay_str} AYLIK LİG BAZLI BAŞARI**\n━━━━━━━━━━━━━━━\n"
    for lig, oran, basarili, toplam in sonuc_listesi:
        ikon = "🟢" if oran >= 55 else ("🟡" if oran >= 45 else "🔴")
        rapor += f"{ikon} **[{lig}]**: %{round(oran, 1)} ({basarili}/{toplam})\n"
    return rapor


def tahmin_turu_basari_analizi():
    if not os.path.exists(LOG_DOSYASI):
        return "🎯 **TAHMİN TÜRÜ ANALİZİ:** Henüz kayıt yok."
    try:
        with open(LOG_DOSYASI, 'r', encoding='utf-8') as f:
            kayitlar = json.load(f)
    except Exception:
        return "Log dosyası okunamadı."

    kontrol_edilenler = [x for x in kayitlar if x.get('sonuc_kontrol_edildi', False) and 'tahmin' in x]
    if not kontrol_edilenler:
        return "🎯 **TAHMİN TÜRÜ ANALİZİ:** Sonuçlanan maç yok."

    tur_istatistikleri = {}
    for k in kontrol_edilenler:
        tur = k['tahmin']
        tuttu = k.get('tuttu', False)
        if tur not in tur_istatistikleri:
            tur_istatistikleri[tur] = {'toplam': 0, 'basarili': 0}
        tur_istatistikleri[tur]['toplam'] += 1
        if tuttu:
            tur_istatistikleri[tur]['basarili'] += 1

    sonuc_listesi = []
    for tur, veri in tur_istatistikleri.items():
        oran = (veri['basarili'] / veri['toplam']) * 100 if veri['toplam'] > 0 else 0
        sonuc_listesi.append((tur, oran, veri['basarili'], veri['toplam']))

    sonuc_listesi.sort(key=lambda x: x[1], reverse=True)

    rapor = "🎯 **TAHMİN TÜRLERİ BAŞARI**\n━━━━━━━━━━━━━━━\n"
    for tur, oran, basarili, toplam in sonuc_listesi:
        ikon = "🟢" if oran >= 55 else ("🟡" if oran >= 45 else "🔴")
        rapor += f"{ikon} **[{tur}]**: %{round(oran, 1)} ({basarili}/{toplam})\n"
    return rapor


def json_loglarini_csvye_donustur():
    if not os.path.exists(LOG_DOSYASI):
        return
    try:
        with open(LOG_DOSYASI, 'r', encoding='utf-8') as f:
            kayitlar = json.load(f)
        df = pd.DataFrame(kayitlar)

        hedef_klasor = DRIVE_KLASOR if 'DRIVE_KLASOR' in globals() else "."
        csv_adi = os.path.join(hedef_klasor, f"aylik_tahmin_raporu_{bugun_ay_str}.csv")

        df.to_csv(csv_adi, index=False, encoding='utf-8-sig', sep=';')
    except Exception:
        pass


# --- AKILLI BANKO KUPON OLUŞTURUCU ---
def banko_kupon_olustur(kasa_havuzu):
    if not kasa_havuzu:
        return "⚠️ Banko kupon için yeterli maç yok."
    secilen_maclar = kasa_havuzu[:3]
    banko_mesaj = "🎯 **GÜNÜN ÖNERİLEN BANKO KUPONU**\n━━━━━━━━━━━━━━━\n"
    for idx, (puan, mac_str) in enumerate(secilen_maclar, 1):
        banko_mesaj += f"*{idx}.* {mac_str}\n"
    banko_mesaj += "\n💡 *Analist Notu:* Düşük riskli banko seçimler."
    return banko_mesaj


# --- SKOR MOTORLARI ---
def akilli_skor_tahmin(ev_l, dep_l, t_str, h2h_skorlar, bu_sezon_ev, bu_sezon_dep, ev, dep, diff=0.0, hedef_toplam_gol=None):
    ev_at_ort = bu_sezon_ev[bu_sezon_ev['HomeTeam'] == ev]['FTHG'].tail(5).mean()
    dep_at_ort = bu_sezon_dep[bu_sezon_dep['AwayTeam'] == dep]['FTAG'].tail(5).mean()

    ev_l_eff = max(0.35, float(ev_l))
    dep_l_eff = max(0.35, float(dep_l))

    ev_at_ort = ev_at_ort if not np.isnan(ev_at_ort) else ev_l_eff
    dep_at_ort = dep_at_ort if not np.isnan(dep_at_ort) else dep_l_eff

    ev_hedef = (ev_l_eff * 0.65) + (ev_at_ort * 0.35)
    dep_hedef = (dep_l_eff * 0.65) + (dep_at_ort * 0.35)

    abs_diff = abs(diff)
    if abs_diff >= 35:
        beklenen_fark = min(2.5, 0.8 + (abs_diff / 55.0))
        if diff > 0:
            ev_hedef = max(ev_hedef, dep_hedef + beklenen_fark)
        else:
            dep_hedef = max(dep_hedef, ev_hedef + beklenen_fark)

    h2h_counts = pd.Series(h2h_skorlar).value_counts().to_dict() if h2h_skorlar else {}
    h2h_toplam = sum(h2h_counts.values()) if h2h_counts else 0
    skor_puanlari = {}

    for i in range(6):
        for j in range(6):
            current_skor = f"{i}-{j}"
            if "MS 1" in t_str and i <= j:
                continue
            if "MS 2" in t_str and j <= i:
                continue
            if "MS 0" in t_str and i != j:
                continue
            if "2.5 ÜST" in t_str and (i + j) < 3:
                continue
            if "2.5 ALT" in t_str and (i + j) >= 3:
                continue
            if "KG VAR" in t_str and (i == 0 or j == 0):
                continue
            if "KG YOK" in t_str and (i > 0 and j > 0):
                continue
            if "ÇŞ 1X" in t_str and i < j:
                continue
            if "ÇŞ X2" in t_str and j < i:
                continue

            p_poisson = poisson.pmf(i, ev_l_eff) * poisson.pmf(j, dep_l_eff)
            puan = (p_poisson * 100.0) + 0.5

            if h2h_toplam > 0 and current_skor in h2h_counts:
                h2h_oran = h2h_counts[current_skor] / h2h_toplam
                puan += h2h_oran * 10.0

            gol_fark_ev = abs(i - ev_hedef)
            gol_fark_dep = abs(j - dep_hedef)
            puan += max(0.0, 5.0 - (1.8 * (gol_fark_ev + gol_fark_dep)))

            if hedef_toplam_gol is not None:
                toplam_fark = abs((i + j) - hedef_toplam_gol)
                puan += max(0.0, 3.0 - (1.2 * toplam_fark))

            if abs_diff >= 35 and ((diff > 0 and i > j) or (diff < 0 and j > i)):
                puan *= (1.0 + min(0.30, (abs_diff - 35) / 150.0))

            if ("2.5 ÜST" in t_str or "KG VAR" in t_str) and (i + j) < 3:
                puan *= 0.35

            skor_puanlari[current_skor] = puan

    if not skor_puanlari:
        return f"{max(1, round(ev_hedef))}-{max(0, round(dep_hedef))}", 50.0

    best_skor = max(skor_puanlari, key=skor_puanlari.get)
    toplam_puan = sum(skor_puanlari.values())
    guven_yuzdesi = round(min(max((skor_puanlari[best_skor] / toplam_puan) * 100, 25.0), 85.0), 1)
    return best_skor, guven_yuzdesi


def akilli_iy_skor_tahmin(ms_skor, ev_l, dep_l, bu_sezon_ev, bu_sezon_dep, ev, dep, h2h_iy_skorlar):
    ms_e, ms_d = map(int, ms_skor.split('-'))
    ev_iy_gol_ort = bu_sezon_ev[bu_sezon_ev['HomeTeam'] == ev]['HTHG'].tail(10).mean()
    dep_iy_gol_ort = bu_sezon_dep[bu_sezon_dep['AwayTeam'] == dep]['HTAG'].tail(10).mean()

    ev_iy_gol_ort = ev_iy_gol_ort if not np.isnan(ev_iy_gol_ort) else (ev_l * 0.45)
    dep_iy_gol_ort = dep_iy_gol_ort if not np.isnan(dep_iy_gol_ort) else (dep_l * 0.45)

    ev_iy_sav = ilk_yari_savunma_verimliligi(bu_sezon_ev, ev, 'H')
    dep_iy_sav = ilk_yari_savunma_verimliligi(bu_sezon_dep, dep, 'A')

    iy_ev_l = max(0.15, ((ev_l * 0.35) + (ev_iy_gol_ort * 0.65)) * dep_iy_sav)
    iy_dep_l = max(0.15, ((dep_l * 0.35) + (dep_iy_gol_ort * 0.65)) * ev_iy_sav)

    h2h_counts = pd.Series(h2h_iy_skorlar).value_counts().to_dict() if h2h_iy_skorlar else {}
    iy_puanlari = {}

    for i in range(ms_e + 1):
        for j in range(ms_d + 1):
            current_skor = f"{i}-{j}"
            puan = 1.0
            if current_skor in h2h_counts:
                puan += (h2h_counts[current_skor] * 2.0)

            p_poisson_iy = poisson.pmf(i, iy_ev_l) * poisson.pmf(j, iy_dep_l)
            puan += (p_poisson_iy * 10.0)

            toplam_ms_gol = ms_e + ms_d
            toplam_iy_gol = i + j
            if toplam_ms_gol >= 3 and toplam_iy_gol == 0:
                puan *= 0.35
            elif toplam_ms_gol >= 4 and toplam_iy_gol >= 1:
                puan *= 1.4

            iy_puanlari[current_skor] = puan

    if not iy_puanlari:
        return f"{min(1, ms_e // 2)}-{min(1, ms_d // 2)}"
    return max(iy_puanlari, key=iy_puanlari.get)


def akilli_iy2_skor_tahmin(ms_skor, iy_skor, ev_l, dep_l, bu_sezon_ev, bu_sezon_dep, ev, dep, h2h_iy2_skorlar, t_str=""):
    ms_e, ms_d = map(int, ms_skor.split('-'))
    iy_e, iy_d = map(int, iy_skor.split('-'))

    iy2_e = max(0, ms_e - iy_e)
    iy2_d = max(0, ms_d - iy_d)
    return f"{iy2_e}-{iy2_d}"


def telegram_gonder(mesaj, session=None):
    client = session if session is not None else requests
    limit = 4000
    parcalar = []
    if len(mesaj) <= limit:
        parcalar = [mesaj]
    else:
        mevcut = ""
        for satir in mesaj.split("\n"):
            if len(mevcut) + len(satir) + 1 > limit:
                if mevcut:
                    parcalar.append(mevcut)
                mevcut = satir
            else:
                mevcut = f"{mevcut}\n{satir}" if mevcut else satir
        if mevcut:
            parcalar.append(mevcut)

    for parca in parcalar:
        try:
            client.post(
                f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                data={"chat_id": CHAT_ID, "text": parca, "parse_mode": "Markdown"},
                timeout=15,
                verify=False
            )
            if len(parcalar) > 1:
                time.sleep(0.5)
        except Exception:
            pass


# --- VERİ ÇEKME ---
sezonlar = ['1516', '1617', '1718', '1819', '1920', '2021', '2122', '2223', '2324', '2425', '2526', '2627']
ligler = ['E0', 'E1', 'D1', 'D2', 'SP1', 'SP2', 'I1', 'T1', 'F1', 'N1', 'P1', 'B1', 'SC0']
arsiv_data = []

http_session = requests.Session()

for s in sezonlar:
    for l in ligler:
        try:
            r = http_session.get(f'https://www.football-data.co.uk/mmz4281/{s}/{l}.csv', timeout=7, verify=False)
            if r.status_code == 200:
                df = pd.read_csv(StringIO(r.text), on_bad_lines='skip')
                cols = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'HTHG', 'HTAG', 'FTR', 'HTR', 'HC', 'AC', 'Div']
                temp = df[[c for c in cols if c in df.columns]].dropna(subset=['HomeTeam', 'AwayTeam', 'FTR']).copy()
                temp['Sezon'] = str(s)
                arsiv_data.append(temp)
        except Exception:
            continue

db = pd.concat(arsiv_data, ignore_index=True) if arsiv_data else pd.DataFrame(
    columns=['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'HTHG', 'HTAG', 'FTR', 'HTR', 'HC', 'AC', 'Div', 'Sezon']
)
db['Date'] = pd.to_datetime(db['Date'], dayfirst=True, errors='coerce')
db = db.sort_values('Date').reset_index(drop=True)
db['HomeTeam'] = db['HomeTeam'].astype(str).str.strip()
db['AwayTeam'] = db['AwayTeam'].astype(str).str.strip()

if MANUEL_MACLAR:
    bugun_maclari = MANUEL_MACLAR
else:
    try:
        r_fixtures = http_session.get("https://www.football-data.co.uk/fixtures.csv", timeout=10, verify=False).text
        bugun_maclari_df = pd.read_csv(StringIO(r_fixtures))
        bugun_maclari = bugun_maclari_df[
            (bugun_maclari_df['Date'] == bugun) |
            (bugun_maclari_df['Date'] == bugun[:-4] + bugun[-2:])
        ].to_dict('records')
    except Exception:
        bugun_maclari = []

kod_map, ters_map = {'H': '1', 'D': 'X', 'A': '2'}, {'1': '2', 'X': 'X', '2': '1'}
mac_kayitlari = []
kasa_havuzu, gol6_havuzu, iyms_havuzu, ust25_havuzu = [], [], [], []
bugun_log_listesi = []

for row in bugun_maclari:
    ev, dep = str(row['HomeTeam']).strip(), str(row['AwayTeam']).strip()
    ham_saat_str = str(row['Time']).strip() if 'Time' in row else "00:00"
    if MANUEL_MACLAR:
        ham_saat = ham_saat_str
    else:
        try:
            dt_obj = datetime.strptime(ham_saat_str, "%H:%M")
            tsi_saat_obj = dt_obj + timedelta(hours=TSI_OFFSET)
            ham_saat = tsi_saat_obj.strftime("%H:%M")
        except Exception:
            ham_saat = ham_saat_str

    gecmis = db[((db['HomeTeam'] == ev) & (db['AwayTeam'] == dep)) | ((db['HomeTeam'] == dep) & (db['AwayTeam'] == ev))]

    bu_sezon_ev = db[((db['HomeTeam'] == ev) | (db['AwayTeam'] == ev)) & (db['Sezon'] == '2627')]
    if len(bu_sezon_ev) < 5:
        bu_sezon_ev = db[((db['HomeTeam'] == ev) | (db['AwayTeam'] == ev)) & (db['Sezon'].isin(['2526', '2627']))].tail(5)

    bu_sezon_dep = db[((db['HomeTeam'] == dep) | (db['AwayTeam'] == dep)) & (db['Sezon'] == '2627')]
    if len(bu_sezon_dep) < 5:
        bu_sezon_dep = db[((db['HomeTeam'] == dep) | (db['AwayTeam'] == dep)) & (db['Sezon'].isin(['2526', '2627']))].tail(5)

    if bu_sezon_ev.empty or bu_sezon_dep.empty:
        continue

    lig_kodu = mac_ligini_tespit_et(row, db, ev, dep, simdi_tsi)
    lig_carpani = LIG_CARPANLARI.get(lig_kodu, 1.0)
    ev_seri, dep_seri = seri_bul(bu_sezon_ev, ev), seri_bul(bu_sezon_dep, dep)

    g_ev = ((get_ppg(bu_sezon_ev, ev, 'genel') * 40) + (get_ppg(bu_sezon_ev.tail(5), ev, 'Home') * 35) + (seri_puani_hesapla(ev_seri) * 25)) * lig_carpani
    g_dep = ((get_ppg(bu_sezon_dep, dep, 'genel') * 40) + (get_ppg(bu_sezon_dep.tail(5), dep, 'Away') * 35) + (seri_puani_hesapla(dep_seri) * 25)) * lig_carpani
    g_ev += dinamik_big_team_bonus(ev, ev_seri)
    g_dep += dinamik_big_team_bonus(dep, dep_seri)

    diff = g_ev - g_dep
    abs_diff = abs(diff)
    ev_sav, dep_sav = savunma_verimliligi(bu_sezon_ev, ev, 'H'), savunma_verimliligi(bu_sezon_dep, dep, 'A')

    ust_oran = len(gecmis[gecmis['FTHG'] + gecmis['FTAG'] >= 3]) / len(gecmis) if not gecmis.empty else 0.5
    kgv_oran = len(gecmis[(gecmis['FTHG'] > 0) & (gecmis['FTAG'] > 0)]) / len(gecmis) if not gecmis.empty else 0.5

    ev_son5 = bu_sezon_ev.tail(5)
    dep_son5 = bu_sezon_dep.tail(5)

    ev_ust_oran_sezon = len(bu_sezon_ev[(bu_sezon_ev['FTHG'] + bu_sezon_ev['FTAG']) >= 3]) / len(bu_sezon_ev)
    dep_ust_oran_sezon = len(bu_sezon_dep[(bu_sezon_dep['FTHG'] + bu_sezon_dep['FTAG']) >= 3]) / len(bu_sezon_dep)
    ev_son5_ust = len(ev_son5[(ev_son5['FTHG'] + ev_son5['FTAG']) >= 3]) / len(ev_son5)
    dep_son5_ust = len(dep_son5[(dep_son5['FTHG'] + dep_son5['FTAG']) >= 3]) / len(dep_son5)

    final_ust_skor = (ust_oran * 0.4) + (((ev_ust_oran_sezon + dep_ust_oran_sezon + ev_son5_ust + dep_son5_ust) / 4) * 0.6)

    min_mac = 5
    ev_kg_oran = 0.5 if len(bu_sezon_ev) < min_mac else len(bu_sezon_ev[(bu_sezon_ev['FTHG'] > 0) & (bu_sezon_ev['FTAG'] > 0)]) / len(bu_sezon_ev)
    dep_kg_oran = 0.5 if len(bu_sezon_dep) < min_mac else len(bu_sezon_dep[(bu_sezon_dep['FTHG'] > 0) & (bu_sezon_dep['FTAG'] > 0)]) / len(bu_sezon_dep)
    final_kg_skor = (kgv_oran * 0.4) + (((ev_kg_oran + dep_kg_oran) / 2) * 0.6)

    ev_tempo = (ev_son5['FTHG'] + ev_son5['FTAG']).mean()
    dep_tempo = (dep_son5['FTHG'] + dep_son5['FTAG']).mean()
    mac_tempo = (ev_tempo + dep_tempo) / 2

    if mac_tempo < 1.9:
        final_ust_skor *= 0.92
        final_kg_skor *= 0.94
    elif mac_tempo > 3.0:
        final_ust_skor *= 1.05
        final_kg_skor *= 1.03

    ust_kg_esik, alt_kgyok_esik = LIG_GOL_ESIKLERI.get(lig_kodu, (0.60, 0.42))

    if abs_diff < 15:
        if final_ust_skor >= ust_kg_esik:
            t_str = "2.5 ÜST"
        elif final_kg_skor >= ust_kg_esik:
            t_str = "KG VAR"
        elif final_ust_skor <= alt_kgyok_esik or mac_tempo < 2.0:
            t_str = "2.5 ALT"
        elif final_kg_skor <= alt_kgyok_esik:
            t_str = "KG YOK"
        else:
            t_str = "ÇŞ 1X" if diff >= 0 else "ÇŞ X2"
    elif abs_diff <= 35:
        if diff > 0:
            t_str = "MS 1" if ev_sav < 0.80 else "ÇŞ 1X"
        else:
            t_str = "MS 2" if dep_sav < 0.80 else "ÇŞ X2"
    else:
        t_str = "MS 1" if diff > 0 else "MS 2"

    guven_etiketi = guven_seviyesi_belirle(abs_diff, final_ust_skor, final_kg_skor)

    alt_diff_esik, ust_diff_esik = LIG_DIFF_ESIKLERI.get(lig_kodu, (15.0, 35.0))
    kasa_puani = abs_diff

    if lig_kodu in ZAYIF_LIGLER:
        if abs_diff < alt_diff_esik:
            if final_ust_skor >= ust_kg_esik:
                t_str = "2.5 ÜST"
            elif final_kg_skor >= ust_kg_esik:
                t_str = "KG VAR"
            else:
                t_str = "ÇŞ 1X" if diff >= 0 else "ÇŞ X2"
        elif t_str == "MS 2" and not (diff <= -ust_diff_esik and dep_sav < 0.75):
            t_str = "ÇŞ X2"
        elif t_str == "MS 1" and not (diff >= ust_diff_esik and ev_sav < 0.75):
            t_str = "ÇŞ 1X"

        kasa_puani = abs_diff * 0.75
        if t_str in {"MS 1", "MS 2"}:
            guven_etiketi = "🟡 [ORTA GÜVEN]" if abs_diff >= ust_diff_esik else "🔴 [RİSKLİ]"
        elif "ÇŞ" in t_str and guven_etiketi == "🟢 [YÜKSEK GÜVEN]":
            guven_etiketi = "🟡 [ORTA GÜVEN]"

    sinyal_ozeti = f"Fark:{abs_diff:.1f} | ÜST:{final_ust_skor:.2f} | KG:{final_kg_skor:.2f} | Tempo:{mac_tempo:.2f}"

    lig_ort = lig_ortalamasi_hesapla(db, lig_kodu)
    ev_ev_mac = bu_sezon_ev[bu_sezon_ev['HomeTeam'] == ev]
    dep_dep_mac = bu_sezon_dep[bu_sezon_dep['AwayTeam'] == dep]

    ev_atak = ev_ev_mac['FTHG'].mean() if not ev_ev_mac.empty else lig_ort
    dep_atak = dep_dep_mac['FTAG'].mean() if not dep_dep_mac.empty else lig_ort
    ev_atak = lig_ort if np.isnan(ev_atak) else ev_atak
    dep_atak = lig_ort if np.isnan(dep_atak) else dep_atak

    ev_l = max(0.5, (ev_atak * 0.8 + lig_ort * 0.2) * (1.6 * dep_sav))
    dep_l = max(0.5, (dep_atak * 0.8 + lig_ort * 0.2) * (1.6 * ev_sav))

    if abs_diff >= 35:
        fark_carpani = 1.0 + min(0.35, (abs_diff - 35) / 150.0)
        if diff > 0:
            ev_l *= fark_carpani
            dep_l /= fark_carpani
        else:
            dep_l *= fark_carpani
            ev_l /= fark_carpani

    ev_l = min(max(0.4, ev_l), 3.2)
    dep_l = min(max(0.4, dep_l), 2.8)
    lam_toplam = ev_l + dep_l

    gol6_prob = altmis_gol_olasilik(ev_l, dep_l)
    if gol6_prob >= GOL6_MIN_OLASILIK and lam_toplam >= 3.4:
        gol6_havuzu.append((gol6_prob, f"💣 {ev}-{dep} | 6+ GOL (%{round(gol6_prob * 100, 1)})"))

    p_alt_25 = sum(poisson.pmf(i, lam_toplam) for i in range(3))
    ust25_prob = max(0.0, 1.0 - p_alt_25)

    if ust25_prob >= 0.52 or final_ust_skor >= 0.60:
        ust25_havuzu.append((ust25_prob, f"🔥 {ev}-{dep} | 2.5 ÜST (%{round(ust25_prob * 100, 1)})"))

    skor_l = [
        f"{int(m['FTHG'])}-{int(m['FTAG'])}" if m['HomeTeam'] == ev else f"{int(m['FTAG'])}-{int(m['FTHG'])}"
        for _, m in gecmis.iterrows()
    ]
    iy_skor_l = [
        f"{int(m['HTHG'])}-{int(m['HTAG'])}" if m['HomeTeam'] == ev else f"{int(m['HTAG'])}-{int(m['HTHG'])}"
        for _, m in gecmis.iterrows() if 'HTHG' in m and not pd.isna(m['HTHG'])
    ]
    iy2_skor_l = [
        f"{max(0, int(m['FTHG']) - int(m['HTHG']))}-{max(0, int(m['FTAG']) - int(m['HTAG']))}"
        if m['HomeTeam'] == ev
        else f"{max(0, int(m['FTAG']) - int(m['HTAG']))}-{max(0, int(m['FTHG']) - int(m['HTHG']))}"
        for _, m in gecmis.iterrows()
        if 'HTHG' in m and 'HTAG' in m and not pd.isna(m['HTHG']) and not pd.isna(m['HTAG'])
    ]

    iyms_l = []
    for _, m in gecmis.iterrows():
        if 'HTR' in m and not pd.isna(m['HTR']):
            iy, ms = kod_map.get(m['HTR'], 'X'), kod_map.get(m['FTR'], 'X')
            if m['HomeTeam'] != ev:
                iy, ms = ters_map.get(iy, 'X'), ters_map.get(ms, 'X')
            iyms_l.append(f"{iy}/{ms}")

    iyms_ozet = " | ".join([f"{k}({v}x)" for k, v in pd.Series(iyms_l).value_counts().head(3).items()]) if iyms_l else "Veri Yok"
    if iyms_l:
        top_iyms = pd.Series(iyms_l).value_counts()
        iyms_havuzu.append((top_iyms.iloc[0], f"🕒 {ev}-{dep} | {top_iyms.index[0]}"))

    h_skor, h_prob = akilli_skor_tahmin(
        ev_l, dep_l, t_str, skor_l, bu_sezon_ev, bu_sezon_dep, ev, dep, diff=diff, hedef_toplam_gol=lam_toplam
    )
    skor_e, skor_d = map(int, h_skor.split('-'))
    skor_toplam_gol = skor_e + skor_d

    beklenen_gol = round(float((lam_toplam * 0.5) + (skor_toplam_gol * 0.5)), 2)
    gol_araligi = gol_araligi_belirle(beklenen_gol)

    iy_skor = akilli_iy_skor_tahmin(h_skor, ev_l, dep_l, bu_sezon_ev, bu_sezon_dep, ev, dep, iy_skor_l)
    iy2_skor = akilli_iy2_skor_tahmin(
        h_skor, iy_skor, ev_l, dep_l, bu_sezon_ev, bu_sezon_dep, ev, dep, iy2_skor_l, t_str=t_str
    )

    kasa_havuzu.append((kasa_puani, f"💎 {ev}-{dep} | {t_str} {guven_etiketi}"))

    ev_gol_ort_val = ev_ev_mac['FTHG'].mean() if not ev_ev_mac.empty else 0.0
    dep_gol_ort_val = dep_dep_mac['FTAG'].mean() if not dep_dep_mac.empty else 0.0
    ev_gol_ort_val = 0.0 if np.isnan(ev_gol_ort_val) else ev_gol_ort_val
    dep_gol_ort_val = 0.0 if np.isnan(dep_gol_ort_val) else dep_gol_ort_val

    ev_korner_ort = ev_ev_mac['HC'].mean() if ('HC' in ev_ev_mac.columns and not ev_ev_mac.empty) else 0.0
    dep_korner_ort = dep_dep_mac['AC'].mean() if ('AC' in dep_dep_mac.columns and not dep_dep_mac.empty) else 0.0
    ev_korner_ort = 0.0 if np.isnan(ev_korner_ort) else ev_korner_ort
    dep_korner_ort = 0.0 if np.isnan(dep_korner_ort) else dep_korner_ort

    rapor = (
        f"⏰ {ham_saat} | [{lig_kodu}] {ev} - {dep}\n"
        f"🛡️ GÜVEN: {guven_etiketi}\n"
        f"🎯 TAHMİN: {t_str}\n"
        f"⚽ TAHMİNİ GOL SAYISI: {beklenen_gol:.1f} (Skor: {skor_toplam_gol} | {gol_araligi})\n"
        f"📶 SİNYALLER: {sinyal_ozeti}\n"
        f"🎲 SKOR TAHMİNİ: {h_skor} (%{h_prob})\n"
        f"⏱️ İLK YARI SKORU: {iy_skor}\n"
        f"⏱️ İKİNCİ YARI SKORU: {iy2_skor}\n"
        f"📍 EN ÇOK ÇIKAN 3 MS SKOR: {', '.join([f'{s}({v}x)' for s, v in pd.Series(skor_l).value_counts().head(3).items()]) if skor_l else 'Veri Yok'}\n"
        f"🕒 EN ÇOK ÇIKAN 3 İY/MS: {iyms_ozet}\n"
        f"🧤 KG VAR: {len(gecmis[(gecmis['FTHG'] > 0) & (gecmis['FTAG'] > 0)])}x | KG YOK: {len(gecmis[~((gecmis['FTHG'] > 0) & (gecmis['FTAG'] > 0))])}x\n"
        f"📊 2.5 ÜST: {len(gecmis[gecmis['FTHG'] + gecmis['FTAG'] >= 3])}x | 2.5 ALT: {len(gecmis[gecmis['FTHG'] + gecmis['FTAG'] < 3])}x\n"
        f"⚽ GOL ORT: E({ev_gol_ort_val:.1f}) D({dep_gol_ort_val:.1f})\n"
        f"🚩 KORNER ORT: E({ev_korner_ort:.1f}) D({dep_korner_ort:.1f})\n"
        f"📈 FORM: E({ev_seri}) D({dep_seri})\n───────────────"
    )

    log_kaydi = {
        "tarih": bugun,
        "ay": bugun_ay_str,
        "saat": ham_saat,
        "lig": lig_kodu,
        "ev": ev,
        "dep": dep,
        "tahmin": t_str,
        "beklenen_gol": beklenen_gol,
        "skor_toplam_gol": skor_toplam_gol,
        "gol_araligi": gol_araligi,
        "skor_tahmini": h_skor,
        "iy_skor_tahmini": iy_skor,
        "iy2_skor_tahmini": iy2_skor,
        "guven_etiketi": guven_etiketi,
        "sinyal_ozeti": sinyal_ozeti,
        "sonuc_kontrol_edildi": False,
        "gercek_skor": None,
        "gercek_iy_skor": None,
        "tuttu": None,
        "skor_tuttu": None,
        "bir_gol_farkli_skor": None,
        "iy_skor_tuttu": None
    }

    mac_kayitlari.append({
        "saat_sira": saat_anahtari(ham_saat),
        "saat": ham_saat,
        "lig": lig_kodu,
        "ev": ev,
        "dep": dep,
        "tahmin": t_str,
        "skor": h_skor,
        "beklenen_gol": beklenen_gol,
        "gol_araligi": gol_araligi,
        "rapor": rapor,
        "log": log_kaydi,
    })

# Maçları saate göre sırala
mac_kayitlari.sort(key=lambda x: x["saat_sira"])
analizler_listesi = [m["rapor"] for m in mac_kayitlari]
bugun_log_listesi = [m["log"] for m in mac_kayitlari]

if bugun_log_listesi:
    tahminleri_kaydet(bugun_log_listesi)
    json_loglarini_csvye_donustur()

# --- FİNAL ---
kasa_havuzu.sort(key=lambda x: x[0], reverse=True)
gol6_havuzu.sort(key=lambda x: x[0], reverse=True)
iyms_havuzu.sort(key=lambda x: x[0], reverse=True)
ust25_havuzu.sort(key=lambda x: x[0], reverse=True)

banko_kupon_metni = banko_kupon_olustur(kasa_havuzu)
gecmis_basari_ozeti = gecmis_uclu_sonuclarini_guncelle(db)
skor_basari_metni = skor_tahmini_basari_analizi()
iy_skor_basari_metni = ilk_yari_skoru_basari_analizi()
aylik_lig_analiz_metni = aylik_lig_basari_analizi()
tahmin_turu_analiz_metni = tahmin_turu_basari_analizi()

saat_sirali_liste = "\n".join([
    f"⏰ {m['saat']} | [{m['lig']}] {m['ev']} - {m['dep']} → {m['tahmin']} ({m['skor']} | {m['beklenen_gol']:.1f} gol)"
    for m in mac_kayitlari
]) if mac_kayitlari else "Uygun maç yok"

gol6_secilen = gol6_havuzu[:GOL6_MAX_ADET]

header = f"🏟️ {bugun} BERO TUTARLI ANALİZ\n━━━━━━━━━━━━━━━\n"
header += f"{gecmis_basari_ozeti}\n"
header += f"{skor_basari_metni}\n"
header += f"{iy_skor_basari_metni}\n\n"
header += f"{aylik_lig_analiz_metni}\n\n"
header += f"{tahmin_turu_analiz_metni}\n\n"
header += f"{banko_kupon_metni}\n\n"
header += "🕒 SAATE GÖRE MAÇ LİSTESİ:\n" + saat_sirali_liste + "\n\n"
header += "⭐ KASA KUPONU (TOP 3):\n" + "\n".join([x[1] for x in kasa_havuzu[:3]]) + "\n\n"
header += "⚽ 2.5 ÜST KUPONU (EN İYİ 5):\n" + ("\n".join([x[1] for x in ust25_havuzu[:5]]) if ust25_havuzu else "Uygun maç yok") + "\n\n"
header += f"💣 6 GOL BOMBA (MAX {GOL6_MAX_ADET}):\n" + ("\n".join([x[1] for x in gol6_secilen]) if gol6_secilen else "Uygun maç yok") + "\n\n"
header += "🕒 İY/MS KUPONU (TOP 3):\n" + ("\n".join([x[1] for x in iyms_havuzu[:3]]) if iyms_havuzu else "Veri yetersiz")

telegram_gonder(header, session=http_session)
for i in range(0, len(analizler_listesi), 8):
    telegram_gonder("\n".join(analizler_listesi[i:i + 8]), session=http_session)
    time.sleep(1)
