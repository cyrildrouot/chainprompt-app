import streamlit as st
import google.generativeai as genai
from docx import Document
import pandas as pd
import io
import os
import tempfile

# --- IMPORTS POUR LE SLM LOCAL (NOUVEAU) ---
try:
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.llms import Ollama
    from langchain.prompts import PromptTemplate
    from langchain.chains import RetrievalQA
    LOCAL_DEPS_INSTALLED = True
except ImportError:
    LOCAL_DEPS_INSTALLED = False

# --- CONFIGURATION ---
st.set_page_config(page_title="ChainPrompt Analyzer", layout="wide")
st.title("📱 ChainPrompt: Analyseur Hybride (Cloud & Local)")

# --- GESTIONNAIRE SLM LOCAL (CLASSE INTERNE) ---
class LocalSLMManager:
    def __init__(self, model_name="mistral"):
        self.db_path = "local_db_index"
        self.model_name = model_name
        # On met en cache les embeddings pour ne pas recharger le modèle à chaque clic
        self.embeddings = self._load_embeddings()
        self.vector_store = None
        self.load_existing_db()

    @st.cache_resource
    def _load_embeddings(_self):
        return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    def extract_text_from_docx(self, file):
        doc = Document(file)
        return "\n".join([para.text for para in doc.paragraphs if para.text.strip()])

    def create_knowledge_base(self, uploaded_files):
        """Crée le 'Cerveau' du SLM à partir des fichiers de référence"""
        all_texts = []
        for uploaded_file in uploaded_files:
            if uploaded_file.name.endswith('.docx'):
                text = self.extract_text_from_docx(uploaded_file)
                all_texts.append(text)
            elif uploaded_file.name.endswith('.txt'):
                text = str(uploaded_file.read(), "utf-8")
                all_texts.append(text)
        
        if not all_texts:
            return False

        # Création de la base vectorielle
        self.vector_store = FAISS.from_texts(all_texts, self.embeddings)
        # On sauvegarde en local pour la persistance (optionnel, ici on garde en mémoire vive pour la session)
        # self.vector_store.save_local(self.db_path) 
        return True

    def load_existing_db(self):
        if os.path.exists(self.db_path):
            try:
                self.vector_store = FAISS.load_local(self.db_path, self.embeddings, allow_dangerous_deserialization=True)
            except:
                pass

    def query_slm(self, prompt_instruction, text_to_analyze):
        """Interroge le SLM avec le contexte de la base de données"""
        if not self.vector_store:
            return "⚠️ Erreur : Aucune base de connaissances (SLM) chargée. Veuillez importer vos critères dans la barre latérale."

        llm = Ollama(model=self.model_name)

        # Prompt technique qui injecte le contexte (RAG)
        template = """
        Tu es un assistant expert. Utilise les éléments de contexte suivants (qui sont tes critères de référence) pour répondre à la demande.
        
        CONTEXTE (Critères de référence) :
        {context}

        DEMANDE UTILISATEUR :
        """ + prompt_instruction + """

        TEXTE À ANALYSER :
        {question}

        RÉPONSE :
        """
        
        PROMPT = PromptTemplate(template=template, input_variables=["context", "question"])
        
        chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(search_kwargs={"k": 4}),
            chain_type_kwargs={"prompt": PROMPT}
        )
        
        try:
            res = chain.invoke({"query": text_to_analyze})
            return res['result']
        except Exception as e:
            return f"Erreur Ollama (Vérifiez que l'app tourne) : {e}"

# Instanciation du manager (Singleton pour la session)
if 'slm_manager' not in st.session_state and LOCAL_DEPS_INSTALLED:
    st.session_state.slm_manager = LocalSLMManager()

# --- BARRE LATÉRALE (CONFIG) ---
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # 1. CHOIX DU MODÈLE
    mode_choice = st.radio("Mode de fonctionnement :", ["☁️ Cloud (Gemini)", "🏠 Local SLM (Ollama)"])
    
    api_key = ""
    
    # OPTION A : CLOUD
    if mode_choice == "☁️ Cloud (Gemini)":
        api_key = st.text_input("Clé API Google Gemini", type="password")
        if api_key:
            genai.configure(api_key=api_key)
    
    # OPTION B : LOCAL SLM
    else:
        if not LOCAL_DEPS_INSTALLED:
            st.error("Bibliothèques manquantes. Pip install langchain-community langchain-huggingface faiss-cpu ollama")
        else:
            st.info("Le SLM tourne sur votre machine via Ollama.")
            st.subheader("📚 Base de Connaissances SLM")
            st.caption("Importez ici vos critères (ex: 'Critères Empathie.docx') pour spécialiser le modèle.")
            
            ref_files = st.file_uploader("Documents de Référence", type=['docx', 'txt'], accept_multiple_files=True, key="ref_docs")
            
            if ref_files and st.button("🧠 Construire le SLM"):
                with st.spinner("Assimilation des critères..."):
                    success = st.session_state.slm_manager.create_knowledge_base(ref_files)
                    if success:
                        st.success("SLM Spécialisé prêt !")
                    else:
                        st.error("Erreur de lecture.")

# --- FONCTIONS UTILITAIRES ---
def read_docx(file):
    doc = Document(file)
    return '\n'.join([para.text for para in doc.paragraphs])

def call_ai_generic(instruction, content, mode):
    """Fonction pivot qui appelle soit Gemini soit le SLM Local"""
    if mode == "☁️ Cloud (Gemini)":
        if not api_key: return "Erreur: Clé API manquante"
        try:
            model = genai.GenerativeModel("gemini-1.5-flash")
            response = model.generate_content(f"{instruction}\n\n---\nTEXTE À ANALYSER:\n{content}")
            return response.text
        except Exception as e:
            return f"Erreur Gemini: {e}"
            
    else: # Mode Local SLM
        if 'slm_manager' in st.session_state:
            return st.session_state.slm_manager.query_slm(instruction, content)
        else:
            return "Erreur : Manager SLM non initialisé."

# --- INTERFACE PRINCIPALE ---

# 1. Configuration des Prompts
st.subheader("1. Définition des Prompts en Cascade")
col1, col2, col3 = st.columns(3)
with col1:
    p1_instruction = st.text_area("Prompt 1 (Analyse)", value="Évalue la qualité de ce texte selon les critères fournis en contexte. Relève les points forts/faibles.")
with col2:
    p2_instruction = st.text_area("Prompt 2 (Expertise)", value="Agis comme un expert. Critique ce texte selon une grille rigoureuse basée sur tes connaissances.")
with col3:
    p3_instruction = st.text_area("Prompt 3 (Synthèse)", value="Compare les résultats de l'Analyse 1 et 2. Fais un tableau synoptique.")

# 2. Import des Copies Étudiants
st.subheader("2. Import des Verbatims / Copies à Analyser")
target_files = st.file_uploader("Déposez les fichiers à évaluer ici", type=['docx', 'txt'], accept_multiple_files=True)

# --- EXÉCUTION ---
run_condition = False
if mode_choice == "☁️ Cloud (Gemini)":
    run_condition = (api_key is not None)
else:
    run_condition = True # En local, pas besoin de clé, juste que Ollama tourne

if st.button("🚀 Lancer l'Analyse") and target_files and run_condition:
    
    results_data = []
    progress_bar = st.progress(0)
    
    for index, file in enumerate(target_files):
        # Lecture
        if file.name.endswith('.docx'):
            text_content = read_docx(file)
        else:
            text_content = str(file.read(), "utf-8")
            
        if not text_content.strip():
            continue

        # Exécution Cascade
        with st.spinner(f"Traitement de {file.name} avec {mode_choice}..."):
            
            # Étape 1
            res_1 = call_ai_generic(p1_instruction, text_content, mode_choice)
            
            # Étape 2
            res_2 = call_ai_generic(p2_instruction, text_content, mode_choice)
            
            # Étape 3 (Synthèse)
            context_comparison = f"RÉSULTAT 1:\n{res_1}\n\nRÉSULTAT 2:\n{res_2}"
            res_3 = call_ai_generic(p3_instruction, context_comparison, mode_choice)

            results_data.append({
                "Fichier": file.name,
                "Analyse 1": res_1,
                "Analyse 2": res_2,
                "Synthèse": res_3
            })
        
        progress_bar.progress((index + 1) / len(target_files))

    st.success("✅ Analyse terminée !")
    
    # Export
    df = pd.DataFrame(results_data)
    st.dataframe(df)
    
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine='xlsxwriter') as writer:
        df.to_excel(writer, index=False, sheet_name='Rapport')
    
    st.download_button(
        label="📥 Télécharger Excel",
        data=buffer.getvalue(),
        file_name="Rapport_Analyse.xlsx",
        mime="application/vnd.ms-excel"
    )

elif st.button("🚀 Lancer l'Analyse"):
    st.error("⚠️ Vérifiez votre Clé API ou la configuration Local SLM.")
