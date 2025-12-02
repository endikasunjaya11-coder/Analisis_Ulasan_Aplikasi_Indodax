import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

# ========= PAGE CONFIG =========
st.set_page_config(
    page_title="Analisis Sentimen INDODAX",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========= CUSTOM CSS =========
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        color: white;
        margin-bottom: 20px;
    }
    .stat-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 10px 0;
    }
    .sentiment-positive {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 20px;
        border-radius: 8px;
        color: white;
        font-weight: bold;
        text-align: center;
        font-size: 18px;
    }
    .sentiment-negative {
        background: linear-gradient(135deg, #ee0979 0%, #ff6a00 100%);
        padding: 20px;
        border-radius: 8px;
        color: white;
        font-weight: bold;
        text-align: center;
        font-size: 18px;
    }
    .sentiment-neutral {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 20px;
        border-radius: 8px;
        color: white;
        font-weight: bold;
        text-align: center;
        font-size: 18px;
    }
</style>
""", unsafe_allow_html=True)

# ========= FUNCTION LOAD MODEL =========
@st.cache_resource
def load_models():
    with open("random_forest_model.pkl", "rb") as f:
        rf = pickle.load(f)

    with open("knn_model.pkl", "rb") as f:
        knn = pickle.load(f)

    with open("tfidf_vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)

    with open("label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    return rf, knn, tfidf, label_encoder


# Load model only once
rf_model, knn_model, tfidf_vectorizer, label_encoder = load_models()

# ========= SIDEBAR NAVIGATION =========
with st.sidebar:
    st.markdown("## 🎯 Menu Navigasi")
    page = st.radio(
        "Pilih Halaman:",
        ["📈 Dashboard", "🔍 Prediksi Sentimen", "📁 Analisis CSV", "📊 Evaluasi Model"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown("### ℹ️ Tentang Aplikasi")
    st.info("""
    **Analisis Sentimen INDODAX**
    
    Aplikasi ini menggunakan Machine Learning untuk menganalisis sentimen ulasan aplikasi INDODAX.
    
    **Model yang digunakan:**
    - Random Forest
    - K-Nearest Neighbors (KNN)
    
    **Dataset:** Ulasan aplikasi INDODAX dari berbagai pengguna
    """)
    
    st.markdown("---")
    st.markdown("### 📊 Statistik")
    st.metric("Model Status", "✅ Ready")
    st.metric("Vectorizer", "TF-IDF")

# ========= PAGE: DASHBOARD =========
if page == "📈 Dashboard":
    st.markdown('<div class="main-header"><h1>📊 Dashboard Analisis Sentimen</h1></div>', unsafe_allow_html=True)
    
    st.write("Selamat datang di Dashboard Analisis Sentimen INDODAX. Aplikasi ini dirancang untuk membantu menganalisis sentimen dari ulasan pengguna.")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="stat-card">
            <h3>🤖 Model ML</h3>
            <p>2 Model tersedia</p>
            <p>RF & KNN</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="stat-card">
            <h3>🎯 Akurasi</h3>
            <p>Tinggi</p>
            <p>Trained & Tested</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="stat-card">
            <h3>📝 Fitur</h3>
            <p>3 Halaman</p>
            <p>Prediksi Batch</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.subheader("🚀 Fitur Aplikasi")
    
    features_col1, features_col2 = st.columns(2)
    
    with features_col1:
        st.write("""
        #### 1️⃣ Prediksi Sentimen Teks
        - Input ulasan secara langsung
        - Pilih model (Random Forest atau KNN)
        - Lihat probabilitas prediksi
        - Analisis real-time
        """)
        
        st.write("""
        #### 2️⃣ Analisis Batch CSV
        - Upload file CSV dengan ulasan
        - Proses banyak ulasan sekaligus
        - Download hasil prediksi
        - Export ke format CSV
        """)
    
    with features_col2:
        st.write("""
        #### 3️⃣ Visualisasi Data
        - Grafik probabilitas sentimen
        - Confidence level display
        - Tabel hasil prediksi
        - Perbandingan model
        """)
        
        st.write("""
        #### 4️⃣ Model Comparison
        - Random Forest (RF)
        - K-Nearest Neighbors (KNN)
        - TF-IDF Vectorizer
        - Label Encoding
        """)
    
    st.markdown("---")
    st.markdown("### 📚 Cara Menggunakan")
    
    with st.expander("📖 Panduan Lengkap", expanded=False):
        st.write("""
        **Langkah 1: Prediksi Sentimen Teks**
        1. Klik menu "🔍 Prediksi Sentimen"
        2. Pilih model (Random Forest atau KNN)
        3. Ketik atau paste ulasan di kolom input
        4. Klik tombol "🔍 Analisis"
        5. Lihat hasil dan probabilitas sentimen
        
        **Langkah 2: Analisis CSV**
        1. Klik menu "📁 Analisis CSV"
        2. Upload file CSV dengan kolom 'review' atau 'content'
        3. Preview data akan ditampilkan
        4. Klik "🚀 Jalankan Analisis Batch"
        5. Download hasil prediksi dalam format CSV
        
        **Tips:**
        - Gunakan Random Forest untuk hasil lebih akurat
        - Gunakan KNN untuk hasil lebih cepat
        - Buat ulasan detail untuk prediksi lebih baik
        - Cek confidence level untuk validasi hasil
        """)

# ========= PAGE: PREDIKSI SENTIMEN =========
elif page == "🔍 Prediksi Sentimen":
    st.markdown('<div class="main-header"><h1>🔍 Analisis Sentimen Teks</h1></div>', unsafe_allow_html=True)
    
    # Pilihan model
    col1, col2 = st.columns([1, 4])
    with col1:
        model_choice = st.radio(
            "Pilih Model:",
            ("Random Forest", "KNN"),
            label_visibility="collapsed"
        )
    
    with col2:
        st.write(f"**Model Terpilih:** `{model_choice}`")
        if model_choice == "Random Forest":
            st.caption("⚡ Lebih akurat, sedikit lebih lambat")
        else:
            st.caption("⚡ Lebih cepat, hasil solid")
    
    st.markdown("---")
    
    # Input teks
    st.subheader("📝 Input Ulasan")
    input_text = st.text_area(
        "Masukkan ulasan pengguna:",
        placeholder="Contoh: Aplikasi ini sangat membantu dalam trading crypto, user interface-nya intuitif dan fiturnya lengkap!",
        height=120,
        label_visibility="collapsed"
    )
    
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        analyze_btn = st.button("🔍 Analisis", use_container_width=True, type="primary")
    with col2:
        clear_btn = st.button("🔄 Clear", use_container_width=True)
    
    if clear_btn:
        st.rerun()
    
    if analyze_btn:
        if input_text.strip() == "":
            st.warning("⚠️ Teks ulasan tidak boleh kosong! Silakan masukkan ulasan terlebih dahulu.")
        else:
            with st.spinner("🔄 Sedang menganalisis sentimen..."):
                # Preprocessing -> TF-IDF transform
                text_vectorized = tfidf_vectorizer.transform([input_text])

                # Pilih model
                if model_choice == "Random Forest":
                    model = rf_model
                else:
                    model = knn_model

                # Prediksi
                prediction = model.predict(text_vectorized)[0]
                sentiment = label_encoder.inverse_transform([prediction])[0]
                
                # Get probabilities
                probabilities = model.predict_proba(text_vectorized)[0]
                classes = label_encoder.classes_

            # Output hasil - Hasil Utama
            st.markdown("---")
            st.subheader("📊 Hasil Analisis")
            
            # Display sentiment result dengan styling
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if sentiment.lower() == "positive":
                    st.markdown('<div class="sentiment-positive">😊 POSITIVE<br/>Sentimen Positif</div>', unsafe_allow_html=True)
                elif sentiment.lower() == "negative":
                    st.markdown('<div class="sentiment-negative">😡 NEGATIVE<br/>Sentimen Negatif</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="sentiment-neutral">😐 NEUTRAL<br/>Sentimen Netral</div>', unsafe_allow_html=True)
            
            with col2:
                st.metric("Confidence Level", f"{max(probabilities):.1%}", delta="Tingkat Kepercayaan")
            
            with col3:
                st.metric("Model Used", model_choice)
            
            # Display probability chart
            st.markdown("---")
            st.subheader("📈 Probabilitas Sentimen untuk Setiap Kelas")
            
            col1, col2 = st.columns([2, 1])
            
            # Bar chart
            with col1:
                fig, ax = plt.subplots(figsize=(10, 5))
                colors = ['#38ef7d' if cls.lower() == 'positive' else '#ff6a00' if cls.lower() == 'negative' else '#00f2fe' 
                         for cls in classes]
                bars = ax.bar(classes, probabilities, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
                
                # Add value labels on bars
                for bar, prob in zip(bars, probabilities):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{prob:.1%}',
                           ha='center', va='bottom', fontweight='bold', fontsize=12)
                
                ax.set_ylabel('Probabilitas', fontsize=12, fontweight='bold')
                ax.set_xlabel('Kelas Sentimen', fontsize=12, fontweight='bold')
                ax.set_title(f'Distribusi Probabilitas - {model_choice}', fontsize=14, fontweight='bold', pad=20)
                ax.set_ylim(0, 1.0)
                ax.grid(axis='y', alpha=0.3, linestyle='--')
                ax.set_facecolor('#f8f9fa')
                fig.patch.set_facecolor('white')
                plt.tight_layout()
                st.pyplot(fig)
            
            # Probability table
            with col2:
                st.write("**Tabel Probabilitas:**")
                prob_df = pd.DataFrame({
                    'Sentimen': classes,
                    'Probabilitas': [f'{p:.2%}' for p in probabilities]
                })
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

# ========= PAGE: ANALISIS CSV =========
elif page == "📁 Analisis CSV":
    st.markdown('<div class="main-header"><h1>📁 Analisis Batch CSV</h1></div>', unsafe_allow_html=True)
    
    # Pilihan model untuk batch
    col1, col2 = st.columns([1, 4])
    with col1:
        batch_model_choice = st.radio(
            "Pilih Model:",
            ("Random Forest", "KNN"),
            label_visibility="collapsed",
            key="batch_model"
        )
    
    with col2:
        st.write(f"**Model Terpilih:** `{batch_model_choice}`")
    
    st.markdown("---")
    
    st.subheader("📤 Upload File CSV")
    st.write("Format file: CSV dengan kolom `review` atau `content`")
    
    uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)

            # Cek kolom yang ada
            available_cols = list(df.columns)
            review_col = None
            
            # Cari kolom "review" atau "content"
            if "review" in df.columns:
                review_col = "review"
            elif "content" in df.columns:
                review_col = "content"
            else:
                st.error(f"❌ File harus memiliki kolom bernama `review` atau `content`!")
                st.write("Kolom yang tersedia:", available_cols)
            
            if review_col:
                st.success(f"✅ File berhasil dimuat! Kolom yang digunakan: `{review_col}`")
                
                st.write("---")
                st.subheader("📊 Preview Data")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Baris", len(df))
                with col2:
                    st.metric("Total Kolom", len(df.columns))
                with col3:
                    st.metric("File Size", f"{uploaded_file.size / 1024:.2f} KB")
                
                st.dataframe(df.head(10), use_container_width=True)
                
                st.markdown("---")
                
                col1, col2 = st.columns([1, 2])
                with col1:
                    analyze_batch_btn = st.button("🚀 Jalankan Analisis Batch", use_container_width=True, type="primary")
                
                if analyze_batch_btn:
                    with st.spinner("⏳ Sedang menganalisis batch data..."):
                        # Select model
                        model = rf_model if batch_model_choice == "Random Forest" else knn_model
                        
                        # Transform and predict
                        X = tfidf_vectorizer.transform(df[review_col].astype(str))
                        y_pred = model.predict(X)
                        y_pred_proba = model.predict_proba(X)
                        
                        # Add results to dataframe
                        df["sentiment_pred"] = label_encoder.inverse_transform(y_pred)
                        df["confidence"] = y_pred_proba.max(axis=1)
                    
                    st.success("✅ Analisis selesai!")
                    
                    st.subheader("📈 Hasil Prediksi")
                    
                    # Statistics
                    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
                    
                    positive_count = (df["sentiment_pred"].str.lower() == "positive").sum()
                    negative_count = (df["sentiment_pred"].str.lower() == "negative").sum()
                    neutral_count = (df["sentiment_pred"].str.lower() == "neutral").sum()
                    
                    with stat_col1:
                        st.metric("😊 Positive", positive_count, f"{positive_count/len(df)*100:.1f}%")
                    with stat_col2:
                        st.metric("😡 Negative", negative_count, f"{negative_count/len(df)*100:.1f}%")
                    with stat_col3:
                        st.metric("😐 Neutral", neutral_count, f"{neutral_count/len(df)*100:.1f}%")
                    with stat_col4:
                        st.metric("Avg Confidence", f"{df['confidence'].mean():.1%}")
                    
                    st.markdown("---")
                    
                    # Distribution chart
                    st.subheader("📊 Distribusi Sentimen")
                    
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        sentiment_counts = df["sentiment_pred"].value_counts()
                        fig, ax = plt.subplots(figsize=(10, 5))
                        colors_map = {'positive': '#38ef7d', 'negative': '#ff6a00', 'neutral': '#00f2fe'}
                        colors = [colors_map.get(s.lower(), '#999999') for s in sentiment_counts.index]
                        bars = ax.bar(sentiment_counts.index, sentiment_counts.values, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
                        
                        for bar in bars:
                            height = bar.get_height()
                            ax.text(bar.get_x() + bar.get_width()/2., height,
                                   f'{int(height)}',
                                   ha='center', va='bottom', fontweight='bold', fontsize=12)
                        
                        ax.set_ylabel('Jumlah', fontsize=12, fontweight='bold')
                        ax.set_xlabel('Sentimen', fontsize=12, fontweight='bold')
                        ax.set_title(f'Distribusi Sentimen - {batch_model_choice}', fontsize=14, fontweight='bold')
                        ax.grid(axis='y', alpha=0.3, linestyle='--')
                        ax.set_facecolor('#f8f9fa')
                        fig.patch.set_facecolor('white')
                        plt.tight_layout()
                        st.pyplot(fig)
                    
                    with col2:
                        st.write("**Ringkasan:**")
                        summary_df = pd.DataFrame({
                            'Sentimen': sentiment_counts.index,
                            'Jumlah': sentiment_counts.values,
                            'Persentase': (sentiment_counts.values / len(df) * 100).round(2)
                        })
                        st.dataframe(summary_df, use_container_width=True, hide_index=True)
                    
                    st.markdown("---")
                    st.subheader("📋 Hasil Lengkap")
                    
                    st.dataframe(df[[review_col, "sentiment_pred", "confidence"]].head(20), use_container_width=True)
                    
                    # Download button
                    st.markdown("---")
                    csv_output = df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="💾 Download Hasil Prediksi (CSV)",
                        data=csv_output,
                        file_name=f"hasil_sentimen_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
        
        except Exception as e:
            st.error(f"❌ Error membaca file: {str(e)}")
    else:
        st.info("👆 Upload file CSV untuk memulai analisis batch")

# ========= PAGE: EVALUASI MODEL =========
elif page == "📊 Evaluasi Model":
    st.markdown('<div class="main-header"><h1>📊 Evaluasi Model</h1></div>', unsafe_allow_html=True)
    
    st.write("Halaman ini menampilkan performa dan metrik evaluasi kedua model Machine Learning (Random Forest dan KNN).")
    
    st.markdown("---")
    
    # Try to load evaluation metrics
    try:
        from model_evaluation import get_model_metrics, get_per_class_metrics
        
        metrics = get_model_metrics()
        
        if metrics is None:
            st.error("❌ Tidak dapat memuat data evaluasi model.")
        else:
            # Tabs for each model
            tab1, tab2 = st.tabs(["🌲 Random Forest", "🔍 K-Nearest Neighbors"])
            
            # ========= RANDOM FOREST TAB =========
            with tab1:
                st.subheader("Random Forest Classifier")
                
                col1, col2, col3, col4 = st.columns(4)
                
                rf_acc = metrics['Random Forest']['accuracy']
                rf_prec = metrics['Random Forest']['precision']
                rf_rec = metrics['Random Forest']['recall']
                rf_f1 = metrics['Random Forest']['f1']
                
                with col1:
                    st.metric("Akurasi", f"{rf_acc:.2%}", delta=None)
                with col2:
                    st.metric("Presisi", f"{rf_prec:.2%}", delta=None)
                with col3:
                    st.metric("Recall", f"{rf_rec:.2%}", delta=None)
                with col4:
                    st.metric("F1-Score", f"{rf_f1:.2%}", delta=None)
                
                st.markdown("---")
                
                # Confusion Matrix
                st.subheader("Confusion Matrix")
                col1, col2 = st.columns([1.5, 1])
                
                with col1:
                    cm_rf = metrics['Random Forest']['confusion_matrix']
                    fig, ax = plt.subplots(figsize=(8, 6))
                    
                    im = ax.imshow(cm_rf, interpolation='nearest', cmap=plt.cm.Blues)
                    ax.figure.colorbar(im, ax=ax)
                    
                    classes = metrics['classes']
                    ax.set(xticks=np.arange(cm_rf.shape[1]),
                           yticks=np.arange(cm_rf.shape[0]),
                           xticklabels=classes,
                           yticklabels=classes,
                           ylabel='True label',
                           xlabel='Predicted label')
                    
                    # Add text annotations
                    thresh = cm_rf.max() / 2.
                    for i in range(cm_rf.shape[0]):
                        for j in range(cm_rf.shape[1]):
                            ax.text(j, i, format(cm_rf[i, j], 'd'),
                                   ha="center", va="center",
                                   color="white" if cm_rf[i, j] > thresh else "black",
                                   fontweight='bold', fontsize=12)
                    
                    fig.tight_layout()
                    st.pyplot(fig)
                
                with col2:
                    st.write("**Interpretasi:**")
                    st.write("""
                    - Diagonal = Prediksi Benar
                    - Off-diagonal = Kesalahan Prediksi
                    - Warna lebih gelap = Nilai lebih tinggi
                    """)
                
                st.markdown("---")
                
                # Per-class metrics
                st.subheader("Metrik Per Kelas")
                rf_per_class = get_per_class_metrics(metrics, 'Random Forest')
                st.dataframe(rf_per_class, use_container_width=True, hide_index=True)
                
                st.markdown("---")
                
                # Classification Report
                st.subheader("Classification Report")
                rf_report = metrics['Random Forest']['classification_report']
                st.json({k: v for k, v in rf_report.items() if k in metrics['classes']})
            
            # ========= KNN TAB =========
            with tab2:
                st.subheader("K-Nearest Neighbors Classifier")
                
                col1, col2, col3, col4 = st.columns(4)
                
                knn_acc = metrics['KNN']['accuracy']
                knn_prec = metrics['KNN']['precision']
                knn_rec = metrics['KNN']['recall']
                knn_f1 = metrics['KNN']['f1']
                
                with col1:
                    st.metric("Akurasi", f"{knn_acc:.2%}", delta=None)
                with col2:
                    st.metric("Presisi", f"{knn_prec:.2%}", delta=None)
                with col3:
                    st.metric("Recall", f"{knn_rec:.2%}", delta=None)
                with col4:
                    st.metric("F1-Score", f"{knn_f1:.2%}", delta=None)
                
                st.markdown("---")
                
                # Confusion Matrix
                st.subheader("Confusion Matrix")
                col1, col2 = st.columns([1.5, 1])
                
                with col1:
                    cm_knn = metrics['KNN']['confusion_matrix']
                    fig, ax = plt.subplots(figsize=(8, 6))
                    
                    im = ax.imshow(cm_knn, interpolation='nearest', cmap=plt.cm.Blues)
                    ax.figure.colorbar(im, ax=ax)
                    
                    classes = metrics['classes']
                    ax.set(xticks=np.arange(cm_knn.shape[1]),
                           yticks=np.arange(cm_knn.shape[0]),
                           xticklabels=classes,
                           yticklabels=classes,
                           ylabel='True label',
                           xlabel='Predicted label')
                    
                    # Add text annotations
                    thresh = cm_knn.max() / 2.
                    for i in range(cm_knn.shape[0]):
                        for j in range(cm_knn.shape[1]):
                            ax.text(j, i, format(cm_knn[i, j], 'd'),
                                   ha="center", va="center",
                                   color="white" if cm_knn[i, j] > thresh else "black",
                                   fontweight='bold', fontsize=12)
                    
                    fig.tight_layout()
                    st.pyplot(fig)
                
                with col2:
                    st.write("**Interpretasi:**")
                    st.write("""
                    - Diagonal = Prediksi Benar
                    - Off-diagonal = Kesalahan Prediksi
                    - Warna lebih gelap = Nilai lebih tinggi
                    """)
                
                st.markdown("---")
                
                # Per-class metrics
                st.subheader("Metrik Per Kelas")
                knn_per_class = get_per_class_metrics(metrics, 'KNN')
                st.dataframe(knn_per_class, use_container_width=True, hide_index=True)
                
                st.markdown("---")
                
                # Classification Report
                st.subheader("Classification Report")
                knn_report = metrics['KNN']['classification_report']
                st.json({k: v for k, v in knn_report.items() if k in metrics['classes']})
            
            # ========= COMPARISON TAB =========
            st.markdown("---")
            st.subheader("🔄 Perbandingan Model")
            
            comparison_data = {
                'Metrik': ['Akurasi', 'Presisi', 'Recall', 'F1-Score'],
                'Random Forest': [rf_acc, rf_prec, rf_rec, rf_f1],
                'KNN': [knn_acc, knn_prec, knn_rec, knn_f1]
            }
            
            comparison_df = pd.DataFrame(comparison_data)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig, ax = plt.subplots(figsize=(10, 5))
                
                x = np.arange(len(comparison_df['Metrik']))
                width = 0.35
                
                bars1 = ax.bar(x - width/2, comparison_df['Random Forest'], width, label='Random Forest', color='#38ef7d', alpha=0.8, edgecolor='black')
                bars2 = ax.bar(x + width/2, comparison_df['KNN'], width, label='KNN', color='#ff6a00', alpha=0.8, edgecolor='black')
                
                ax.set_ylabel('Score', fontsize=12, fontweight='bold')
                ax.set_title('Perbandingan Metrik Model', fontsize=14, fontweight='bold')
                ax.set_xticks(x)
                ax.set_xticklabels(comparison_df['Metrik'])
                ax.legend()
                ax.set_ylim([0, 1.0])
                ax.grid(axis='y', alpha=0.3, linestyle='--')
                ax.set_facecolor('#f8f9fa')
                fig.patch.set_facecolor('white')
                
                # Add value labels
                for bar in bars1 + bars2:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.2%}',
                           ha='center', va='bottom', fontweight='bold', fontsize=10)
                
                plt.tight_layout()
                st.pyplot(fig)
            
            with col2:
                st.write("**Tabel Perbandingan:**")
                st.dataframe(comparison_df, use_container_width=True, hide_index=True)
            
            st.markdown("---")
            
            # Recommendation
            st.subheader("💡 Rekomendasi")
            
            if rf_f1 > knn_f1:
                winner = "Random Forest"
                margin = (rf_f1 - knn_f1) * 100
            else:
                winner = "K-Nearest Neighbors"
                margin = (knn_f1 - rf_f1) * 100
            
            st.success(f"""
            **Model Terbaik:** {winner}
            
            Model ini memiliki F1-Score lebih tinggi **{margin:.2f}%** dibanding model lainnya.
            
            **Untuk Penggunaan:**
            - Gunakan **{winner}** untuk hasil prediksi yang lebih baik
            - Perhatikan Recall untuk meminimalkan False Negatives
            - Perhatikan Precision untuk meminimalkan False Positives
            """)
    
    except ImportError:
        st.warning("⚠️ Module 'model_evaluation' tidak ditemukan. Pastikan file model_evaluation.py ada di folder yang sama.")
        st.info("Akses halaman evaluasi memerlukan model yang sudah dilatih dengan data uji yang tersimpan.")
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        st.info("Pastikan semua file model (.pkl) dan data (.csv) tersedia.")
