from pathlib import Path
from collections import Counter
import cv2
import cvlib as cv
import numpy as np
import streamlit as st
from PIL import Image
from cvlib.object_detection import draw_bbox

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Goruntude Nesne Sayma", page_icon="🔎")
st.title("Goruntude Nesne Sayma")
st.write("YOLO-tiny modeliyle gorseldeki yaygin nesneleri bulur ve sayar.")

yuklenen = st.file_uploader("JPG veya PNG gorseli yukle", type=["jpg", "jpeg", "png"])
image = Image.open(yuklenen).convert("RGB") if yuklenen else None
if image is None:
    st.info("Baslamak icin bir gorsel yukle.")

if image is not None:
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

