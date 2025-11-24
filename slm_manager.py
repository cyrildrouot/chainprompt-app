import os
from docx import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

class LocalSLMManager:
    def __init__(self, model_name="mistral"):
        self.db_path = "local_db_index"
        self.model_name = model_name
        # On utilise un petit modèle d'embedding très rapide et local
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vector_store = None
        self.load_existing_db()

    def extract_text_from_docx(self, file_path):
        """Lit le contenu d'un fichier Word."""
        doc = Document(file_path)
        full_text = []
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text)
        return "\n".join(full_text)

    def create_knowledge_base(self, file_paths):
        """Transforme les fichiers Word en base de données vectorielle (le 'Cerveau' du SLM)."""
        all_texts = []
        for path in file_paths:
            if path.endswith('.docx'):
                text = self.extract_text_from_docx(path)
                all_texts.append(text)
            elif path.endswith('.txt'):
                with open(path, 'r', encoding='utf-8') as f:
                    all_texts.append(f.read())
        
        if not all_texts:
            return False

        # Création de la base de données vectorielle locale (FAISS)
        # Cela "encode" tes critères d'empathie pour que le SLM puisse les retrouver
        self.vector_store = FAISS.from_texts(all_texts, self.embeddings)
        self.vector_store.save_local(self.db_path)
        print("Base de connaissances SLM mise à jour avec succès.")
        return True

    def load_existing_db(self):
        """Charge la base de données existante si elle est là."""
        if os.path.exists(self.db_path):
            self.vector_store = FAISS.load_local(self.db_path, self.embeddings, allow_dangerous_deserialization=True)

    def analyze_interaction(self, dialogue_verbatim):
        """
        Utilise le SLM Local + La Base de Données pour évaluer.
        C'est ici que la magie opère sans internet.
        """
        if not self.vector_store:
            return "Erreur : Aucune base de connaissances active. Veuillez uploader des documents de référence."

        # Configuration du SLM Local (Ollama)
        llm = Ollama(model=self.model_name)

        # Le Prompt Système qui force le modèle à utiliser TA base de données
        prompt_template = """
        Tu es un expert pédagogique en communication médicale empathique.
        Utilise UNIQUEMENT les critères et informations contextuelles ci-dessous (extraits de la base de connaissances) pour évaluer le dialogue.
        
        CONTEXTE (Critères de référence) :
        {context}

        TACHE :
        Évalue le dialogue suivant entre un étudiant et un patient.
        Identifie les points forts et les points à améliorer selon les critères du contexte.
        Sois constructif et précis.

        DIALOGUE À ÉVALUER :
        {question}

        RÉPONSE (en français) :
        """
        
        PROMPT = PromptTemplate(
            template=prompt_template, input_variables=["context", "question"]
        )

        chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(search_kwargs={"k": 3}), # Récupère les 3 meilleurs blocs de critères
            chain_type_kwargs={"prompt": PROMPT}
        )

        # Exécution locale
        result = chain.invoke({"query": dialogue_verbatim})
        return result['result']
