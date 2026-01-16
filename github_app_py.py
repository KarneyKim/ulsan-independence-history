import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
import os

# 페이지 설정
st.set_page_config(page_title="PDF 챗봇", page_icon="💬", layout="wide")

# 카카오톡 스타일 CSS
st.markdown("""
<style>
    .main {background-color: #B2C7D9;}
    .stChatMessage {
        border-radius: 15px;
        padding: 10px 15px;
        margin: 5px 0;
        max-width: 70%;
    }
    [data-testid="stChatMessageContent"] {
        background-color: white;
        border-radius: 15px;
        padding: 12px 16px;
    }
    .user-message {
        background-color: #FFE600 !important;
        margin-left: auto;
    }
    .stTextInput input {
        border-radius: 20px;
        border: 1px solid #ddd;
        padding: 10px 15px;
    }
    .upload-section {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    h1 {color: #3C1E1E; text-align: center;}
</style>
""", unsafe_allow_html=True)

# 세션 상태 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation" not in st.session_state:
    st.session_state.conversation = None
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

def extract_pdf_text(pdf_files):
    """PDF 파일에서 텍스트 추출"""
    text = ""
    for pdf in pdf_files:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def create_vectorstore(text, api_key):
    """벡터 스토어 생성"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=api_key
    )
    vectorstore = FAISS.from_texts(chunks, embeddings)
    return vectorstore

def create_conversation_chain(vectorstore, api_key):
    """대화 체인 생성"""
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.3
    )
    
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )
    
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        memory=memory,
        return_source_documents=True,
        verbose=False
    )
    return conversation_chain

# 메인 UI
st.title("💬 PDF 챗봇")

# API 키 확인
try:
    api_key = st.secrets["GEMINI_API_KEY"]
except:
    st.error("⚠️ API 키가 설정되지 않았습니다. `.streamlit/secrets.toml` 파일을 확인하세요.")
    st.stop()

# 사이드바 - PDF 업로드
with st.sidebar:
    st.header("📄 PDF 업로드")
    
    # test.pdf 자동 로드 옵션
    use_test_pdf = st.checkbox("test.pdf 사용하기", value=False)
    
    pdf_files = []
    if use_test_pdf:
        if os.path.exists("test.pdf"):
            pdf_files = [open("test.pdf", "rb")]
            st.success("✅ test.pdf 로드됨")
        else:
            st.warning("⚠️ test.pdf 파일이 없습니다.")
    else:
        uploaded_files = st.file_uploader(
            "PDF 파일을 업로드하세요",
            type=["pdf"],
            accept_multiple_files=True
        )
        if uploaded_files:
            pdf_files = uploaded_files
    
    if pdf_files and st.button("📊 PDF 처리하기", use_container_width=True):
        with st.spinner("PDF를 분석하는 중..."):
            try:
                # PDF 텍스트 추출
                raw_text = extract_pdf_text(pdf_files)
                
                if not raw_text.strip():
                    st.error("PDF에서 텍스트를 추출할 수 없습니다.")
                else:
                    # 벡터 스토어 생성
                    vectorstore = create_vectorstore(raw_text, api_key)
                    
                    # 대화 체인 생성
                    st.session_state.conversation = create_conversation_chain(vectorstore, api_key)
                    st.session_state.pdf_processed = True
                    st.session_state.messages = []
                    
                    st.success("✅ PDF 처리 완료!")
            except Exception as e:
                st.error(f"오류 발생: {str(e)}")
    
    if st.session_state.pdf_processed:
        st.divider()
        if st.button("🔄 대화 초기화", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

# 메인 채팅 영역
if not st.session_state.pdf_processed:
    st.info("👈 왼쪽 사이드바에서 PDF를 업로드하고 처리해주세요.")
else:
    # 채팅 히스토리 표시
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # 사용자 입력
    if prompt := st.chat_input("PDF에 대해 질문해보세요..."):
        # 사용자 메시지 추가
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # AI 응답 생성
        with st.chat_message("assistant"):
            with st.spinner("생각하는 중..."):
                try:
                    # 시스템 프롬프트 추가
                    enhanced_prompt = f"""다음 질문에 답변해주세요. 
                    
중요 규칙:
- 제공된 PDF 문서의 내용만을 기반으로 답변하세요.
- 문서에 없는 내용을 물어보면 "죄송합니다. 제공된 문서에서 해당 정보를 찾을 수 없습니다."라고 답변하세요.
- 추측하거나 외부 지식을 사용하지 마세요.

질문: {prompt}"""
                    
                    response = st.session_state.conversation({
                        "question": enhanced_prompt
                    })
                    
                    answer = response["answer"]
                    st.markdown(answer)
                    
                    # 응답 저장
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })
                    
                except Exception as e:
                    error_msg = f"오류가 발생했습니다: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })
