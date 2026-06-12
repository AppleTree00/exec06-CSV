import streamlit as st
import pandas as pd

from langchain_core.documents import Document
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

#페이지 기본 설정
st.set_page_config(page_title="CSV Q&A 봇 (In-Memory)", page_icon="📊")
st.title("📊 CSV 데이터 기반 Q&A 봇 (ChromaDB 인메모리)")
st.markdown("ChromaDB를 메모리에만 띄워 파일 경로 오류 없이 안전하고 빠르게 CSV 데이터를 분석합니다.")

st.divider()

# 1. 화면 상단: OpenAI API Key 입력
st.subheader("1. API 설정")
openai_api_key = st.text_input("OpenAI API Key를 입력하세요", type="password", placeholder="sk-...")

st.divider()

# 2. 화면 중간: 파일 업로드
st.subheader("2. CSV 파일 업로드")
uploaded_file = st.file_uploader("분석할 CSV 파일을 선택해주세요", type=["csv"])

# 세션 상태(Session State)를 활용하여 웹페이지가 리프레시되어도 벡터 DB가 유지되도록 설정
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if uploaded_file and openai_api_key:
    if st.button("파일 적용 및 인메모리 DB 구축"):
        with st.spinner("CSV 파일을 분석하고 메모리에 벡터 데이터베이스를 구축 중입니다..."):
            try:
                # [핵심] 파일 저장 없이 Pandas로 파일 스트림을 메모리에서 직접 읽기 (경로 오류 원천 차단)
                try:
                    # engine과 on_bad_lines 옵션을 추가하여 형태가 깨진 행을 무시하고 로드합니다.
                    df = pd.read_csv(uploaded_file, encoding='utf-8', engine='python', on_bad_lines='skip')
                except UnicodeDecodeError:
                    uploaded_file.seek(0) # 파일 포인터 초기화
                    df = pd.read_csv(uploaded_file, encoding='cp949', engine='python', on_bad_lines='skip')

                # DataFrame의 각 행(Row) 데이터를 LangChain Document 객체로 변환
                documents = []
                for index, row in df.iterrows():
                    # 빈 값이 아닌 데이터만 추출하여 "컬럼명: 값" 형태의 문단으로 결합
                    row_content = "\n".join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)])
                    documents.append(Document(page_content=row_content, metadata={"row_index": index}))

                # 임베딩 모델 설정
                embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
                
                # [핵심] persist_directory를 지정하지 않으면 ChromaDB는 자동으로 '휘발성 인메모리' 모드로 작동합니다.
                vectorstore = Chroma.from_documents(documents=documents, embedding=embeddings)
                
                # 생성된 벡터스토어를 스트림릿 세션에 저장
                st.session_state.vectorstore = vectorstore
                st.success("✅ 인메모리 데이터베이스 구축이 완료되었습니다! 아래에서 질문해보세요.")
                
            except Exception as e:
                st.error(f"데이터베이스 구축 중 오류가 발생했습니다: {e}")

elif uploaded_file and not openai_api_key:
    st.warning("⚠️ 파일을 분석하려면 먼저 상단에 OpenAI API Key를 입력해주세요.")

st.divider()

# 3. 화면 하단: 질문하기 및 답변 확인
st.subheader("3. 질문하기")
if st.session_state.vectorstore is not None:
    query = st.text_input("데이터에 대해 궁금한 점을 질문해주세요:")
    
    if st.button("답변 생성"):
        if query:
            with st.spinner("AI가 데이터를 기반으로 답변을 작성 중입니다..."):
                try:
                    # 안정적인 성능의 최신 경량 모델 gpt-4o-mini 활용
                    llm = ChatOpenAI(temperature=0, openai_api_key=openai_api_key, model_name="gpt-4o-mini")
                    
                    # 명시적인 RAG 프롬프트 선언
                    prompt = ChatPromptTemplate.from_template("""
                    다음 제공된 문맥(Context)의 내용을 바탕으로 질문에 친절하고 정확하게 답변하세요.
                    제공된 내용으로 답변을 유추할 수 없다면, 솔직하게 "주어진 데이터에서는 확인할 수 없는 내용입니다."라고 답하세요.
                    
                    Context:
                    {context}
                    
                    Question:
                    {input}
                    """)
                    
                    # 최신 LangChain 권장 방식의 체인 조립
                    document_chain = create_stuff_documents_chain(llm, prompt)
                    retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 4})
                    retrieval_chain = create_retrieval_chain(retriever, document_chain)
                    
                    # 답변 요구 및 결과 출력
                    response = retrieval_chain.invoke({"input": query})
                    
                    st.info("💡 **답변:**")
                    st.write(response["answer"])
                    
                except Exception as e:
                    st.error(f"답변 생성 중 오류가 발생했습니다: {e}")
        else:
            st.warning("⚠️ 질문을 먼저 입력해주세요.")            
else:
    st.info("CSV 파일을 업로드하고 '파일 적용 및 인메모리 DB 구축' 버튼을 눌러야 질문 기능이 활성화됩니다.")