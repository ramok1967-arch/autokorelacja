import streamlit as st
import numpy as np
import hyperspy.api as hs
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, zoom
import imageio
import io
import matplotlib.colors as mcolors

# Konfiguracja strony
st.set_page_config(layout="wide", page_title="HyperScope Web PRO")

# --- FUNKCJE OBLICZENIOWE ---

def intelligent_filter_values(chunk):
    """Logika obliczania filtrów z oryginalnego kodu."""
    size_px = min(chunk.shape)
    noise_level = np.std(chunk[1:, :] - chunk[:-1, :]) / 1.414
    s_low = max(0.25, min(1.4, noise_level / 6.5 if noise_level > 0 else 0.5))
    s_high = max(2.0, size_px * 0.29)
    return round(float(s_low), 2), round(float(s_high), 2)

def compute_acf(chunk):
    """Autokorelacja z usunięciem piku centralnego."""
    f = np.fft.fft2(chunk - chunk.mean())
    acf = np.real(np.fft.fftshift(np.fft.ifft2(f * np.conj(f))))
    mid = acf.shape[0] // 2
    acf[mid-3:mid+4, mid-3:mid+4] = np.percentile(acf, 8)
    return acf

def compute_grid(chunk, n):
    """Generowanie mozaiki GRID (Siatki ACF)."""
    h, w = chunk.shape
    sh, sw = h // n, w // n
    mosaic = np.zeros((n * sh, n * sw), dtype=np.float32)
    for j in range(n):
        for i in range(n):
            sub = chunk[j*sh:(j+1)*sh, i*sw:(i+1)*sw]
            if sub.size < 4: continue
            f = np.fft.fft2(sub - sub.mean())
            acf_sub = np.real(np.fft.fftshift(np.fft.ifft2(f * np.conj(f))))
            mn, mx = acf_sub.min(), acf_sub.max()
            if mx > mn:
                mosaic[j*sh:(j+1)*sh, i*sw:(i+1)*sw] = (acf_sub - mn) / (mx - mn)
    return mosaic, sh, sw

def prepare_for_save(data, target_size=2048):
    """Skalowanie wyniku do 2048x2048 px w kolorystyce magma."""
    mn, mx = data.min(), data.max()
    norm = (data - mn) / (mx - mn) if mx > mn else data
    h, w = data.shape
    factor = target_size / max(h, w)
    scaled = zoom(norm, factor, order=3)
    cmap = plt.get_cmap('magma')
    colored = (cmap(scaled)[:, :, :3] * 255).astype(np.uint8)
    return colored

# --- ZARZĄDZANIE STANEM SESJI ---

if 's_low' not in st.session_state: st.session_state.s_low = 0.0
if 's_high' not in st.session_state: st.session_state.s_high = 0.0
if 'auto_trigger' not in st.session_state: st.session_state.auto_trigger = False

# --- INTERFEJS UŻYTKOWNIKA (SIDEBAR) ---

with st.sidebar:
    st.title("🔬 HyperScope Web")
    up = st.file_uploader("Wgraj plik DM3/DM4", type=['dm3', 'dm4'])
    
    st.markdown("---")
    mode = st.radio("Tryb analizy:", ["Pojedyncze ROI", "Siatka GRID"])
    if mode == "Siatka GRID":
        grid_n = st.slider("Gęstość siatki (NxN)", 2, 20, 8)
    
    roi_size_nm = st.number_input("Rozmiar obszaru [nm]", value=5.0, step=0.5)
    
    st.subheader("Filtracja")
    st.session_state.s_low = st.slider("Sigma Low (rozmycie)", 0.0, 5.0, st.session_state.s_low, 0.05)
    st.session_state.s_high = st.slider("Sigma High (tło)", 0.0, 300.0, st.session_state.s_high, 1.0)
    
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        if st.button("✨ Auto Filter"): st.session_state.auto_trigger = True
    with col_b2:
        if st.button("↺ Reset"):
            st.session_state.s_low = 0.0
            st.session_state.s_high = 0.0
            st.rerun()

# --- GŁÓWNA LOGIKA PROGRAMU ---

if up:
    with open("temp.dm3", "wb") as f: f.write(up.getvalue())
    sig = hs.load("temp.dm3")
    data = np.asarray(sig.data).astype(np.float32)
    scale = sig.axes_manager[0].scale
    
    px_size = int(roi_size_nm / scale)
    h, w = data.shape
    
    col_left, col_right = st.columns([1, 1])
    
    with col_left:
        st.subheader("📍 Nawigacja")
        cx = st.slider("Pozycja X (środek)", 0, w, w//2)
        cy = st.slider("Pozycja Y (środek)", 0, h, h//2)
        
        x1, x2 = max(0, cx-px_size//2), min(w, cx+px_size//2)
        y1, y2 = max(0, cy-px_size//2), min(h, cy+px_size//2)
        roi = data[y1:y2, x1:x2].copy()
        
        if st.session_state.auto_trigger:
            st.session_state.s_low, st.session_state.s_high = intelligent_filter_values(roi)
            st.session_state.auto_trigger = False
            st.rerun()

        fig_m, ax_m = plt.subplots()
        v1, v2 = np.percentile(data, (1, 99.5))
        ax_m.imshow(data, cmap='gray', vmin=v1, vmax=v2)
        ax_m.add_patch(plt.Rectangle((x1, y1), x2-x1, y2-y1, color='yellow', fill=False, lw=1.5))
        ax_m.axis('off')
        st.pyplot(fig_m)

    with col_right:
        st.subheader(f"🔍 Wynik: {mode}")
        
        proc = roi.copy()
        if st.session_state.s_low > 0: 
            proc = gaussian_filter(proc, sigma=st.session_state.s_low)
        if st.session_state.s_high > 0: 
            proc = proc - gaussian_filter(proc, sigma=st.session_state.s_high)
        
        fig_r, ax_r = plt.subplots()
        
        if mode == "Pojedyncze ROI":
            final_res = compute_acf(proc)
            ax_r.imshow(final_res, cmap='magma')
        else:
            final_res, sh, sw = compute_grid(proc, grid_n)
            ax_r.imshow(final_res, cmap='magma')
            for k in range(1, grid_n):
                ax_r.axhline(k*sh-0.5, color='white', lw=0.5, alpha=0.3)
                ax_r.axvline(k*sw-0.5, color='white', lw=0.5, alpha=0.3)
        
        ax_r.axis('off')
        st.pyplot(fig_r)

        # Sekcja eksportu przeniesiona na dół wyniku dla wygody
        st.markdown("---")
        if st.button("🖼️ Przygotuj obraz 2048px do zapisu"):
            img_save = prepare_for_save(final_res, 2048)
            buf = io.BytesIO()
            imageio.imwrite(buf, img_save, format='png')
            st.download_button(
                label="📥 Pobierz plik PNG",
                data=buf.getvalue(),
                file_name=f"HyperScope_{mode}.png",
                mime="image/png"
            )
else:
    st.info("👈 Wgraj plik DM3 lub DM4 w panelu bocznym, aby rozpocząć.")