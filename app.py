import streamlit as st
import google.generativeai as genai
from docx import Document
import pandas as pd
import io

# --- CONFIGURATION ---
st.set_page_config(page_title="ChainPrompt Analyzer", layout="wide")
st.title("📱 ChainPrompt: Analyseur de Documents en Cascade")

# Sidebar pour la clé API (Sécurité)
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Votre Clé API Google Gemini", type="password")
    if api_key:
        genai.configure(api_key=api_key)
    
    st.info("Cette app enchaîne 3 analyses + 1 synthèse sur vos documents.")

# --- FONCTIONS UTILITAIRES ---
def read_docx(file):
    """Extrait le texte d'un fichier Word"""
    doc = Document(file)
    full_text = []
    for para in doc.paragraphs:
        full_text.append(para.text)
    return '\n'.join(full_text)

def call_gemini(prompt, content, model_name="gemini-1.5-flash"):
    """Appelle l'IA avec le contenu et le prompt"""
    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(f"{prompt}\n\n---\nTEXTE À ANALYSER:\n{content}")
        return response.text
    except Exception as e:
        return f"Erreur: {e}"

# --- INTERFACE DE CONFIGURATION DES PROMPTS ---
st.subheader("1. Définition des Prompts en Cascade")
col1, col2, col3 = st.columns(3)

with col1:
    p1_instruction = st.text_area("Prompt 1 (Analyse Standard)", 
                                  value="Évalue la qualité de ce texte. Relève les points forts et faibles.")
with col2:
    p2_instruction = st.text_area("Prompt 2 (Analyse Experte)", 
                                  value="Agis comme un expert académique. Critique ce texte selon une grille rigoureuse : Argumentation, Preuves, Style.")
with col3:
    p3_instruction = st.text_area("Prompt 3 (Comparaison & Synthèse)", 
                                  value="Compare les résultats de l'Analyse 1 et de l'Analyse 2. Fais un tableau synoptique des différences d'interprétation.")

# --- IMPORT DES DOCUMENTS ---
st.subheader("2. Import des Documents (Word/Txt)")
uploaded_files = st.file_uploader("Déposez vos copies d'étudiants ici (200 max)", 
                                  type=['docx', 'txt'], 
                                  accept_multiple_files=True)

# --- EXÉCUTION ---
if st.button("🚀 Lancer l'Analyse en Chaîne") and uploaded_files and api_key:
    
    results_data = []
    progress_bar = st.progress(0)
    
    for index, file in enumerate(uploaded_files):
        # 1. Lecture du fichier
        if file.name.endswith('.docx'):
            text_content = read_docx(file)
        else:
            text_content = str(file.read(), "utf-8")
            
        if not text_content.strip():
            st.warning(f"Le fichier {file.name} semble vide.")
            continue

        # 2. Exécution de la cascade
        with st.spinner(f"Traitement de {file.name}..."):
            # Étape 1
            res_1 = call_gemini(p1_instruction, text_content)
            
            # Étape 2
            res_2 = call_gemini(p2_instruction, text_content)
            
            # Étape 3 (On nourrit l'IA avec les résultats précédents)
            context_comparison = f"RÉSULTAT ANALYSE 1:\n{res_1}\n\n---\nRÉSULTAT ANALYSE 2:\n{res_2}"
            res_3 = call_gemini(p3_instruction, context_comparison)

            # Stockage
            results_data.append({
                "Fichier": file.name,
                "Analyse 1": res_1,
                "Analyse 2": res_2,
                "Synthèse Comparative": res_3
            })
        
        # Mise à jour barre de progression
        progress_bar.progress((index + 1) / len(uploaded_files))

    # --- AFFICHAGE DES RÉSULTATS ---
    st.success("✅ Analyse terminée !")
    
    # Affichage tableau interactif
    df = pd.DataFrame(results_data)
    st.dataframe(df)
    
    # Export Excel pour le collaborateur
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine='xlsxwriter') as writer:
        df.to_excel(writer, index=False, sheet_name='Rapport')
    
    st.download_button(
        label="📥 Télécharger le Rapport Complet (Excel)",
        data=buffer.getvalue(),
        file_name="Rapport_Analyse_Cascade.xlsx",
        mime="application/vnd.ms-excel"
    )

elif st.button("🚀 Lancer l'Analyse") and not api_key:
    st.error("⚠️ Veuillez entrer votre clé API dans la barre latérale.")
