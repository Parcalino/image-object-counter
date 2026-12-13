from pathlib import Path
from collections import Counter
import cv2
import cvlib as cv
import cvlib.utils as cvlib_utils
import numpy as np
import streamlit as st
from PIL import Image
from cvlib.object_detection import draw_bbox

ROOT = Path(__file__).resolve().parent

# cvlib'in indirme cubugunu Streamlit ekraninda sessiz tut.
class SessizCubuk:
    def __init__(self, *args, **kwargs): pass
    def start(self): return self
    def update(self, *args, **kwargs): pass
    def finish(self): pass

cvlib_utils.progressbar.ProgressBar = SessizCubuk

st.set_page_config(page_title="Goruntude Nesne Sayma", page_icon="🔎")
st.title("Goruntude Nesne Sayma")
st.write("YOLO-tiny modeliyle gorseldeki yaygin nesneleri bulur ve sayar.")

ornek = ROOT / "cars.jpeg"
secim = st.radio("Gorsel kaynagi", ["Ornek gorsel", "Dosya yukle"], horizontal=True)
if secim == "Ornek gorsel":
    image = Image.open(ornek).convert("RGB")
else:
    yuklenen = st.file_uploader("JPG veya PNG gorseli", type=["jpg", "jpeg", "png"])
    image = Image.open(yuklenen).convert("RGB") if yuklenen else None

if image:
    st.image(image, caption="Analiz edilecek gorsel", use_container_width=True)
    if st.button("Nesneleri bul", type="primary"):
        with st.spinner("Nesne algilama modeli ilk kullanimda indirilebilir..."):
            rgb = np.asarray(image)
            kutular, etiketler, guvenler = cv.detect_common_objects(rgb, confidence=0.25, model="yolov4-tiny")
            sonuc = draw_bbox(rgb.copy(), kutular, etiketler, guvenler)
        st.image(sonuc, caption="Bulunan nesneler", use_container_width=True)
        sayilar = Counter(etiketler)
        if sayilar:
            st.dataframe({"Nesne": list(sayilar.keys()), "Adet": list(sayilar.values())}, hide_index=True)
            st.metric("Otomobil sayisi", sayilar.get("car", 0))
        else:
            st.info("Bu gorselde nesne bulunamadi.")

