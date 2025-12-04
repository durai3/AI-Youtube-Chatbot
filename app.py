import os
import streamlit as st

from langchain_groq import ChatGroq

from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
# from langchain.chains import create_retrieval_chain
# from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_community.embeddings import HuggingFaceEmbeddings # New import
from langchain.chains import RetrievalQA # New import

from langchain_text_splitters import CharacterTextSplitter  # New package
# from langchain_core.prompts import ChatPromptTemplate


from pytube import YouTube
from youtube_transcript_api import(
    YouTubeTranscriptApi,
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
    CouldNotRetrieveTranscript
)

from dotenv import load_dotenv

load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

# getting the transcipt
def get_youtube_transcript(url):
    try:
        video_id = YouTube(url).video_id
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        # Assuming English is the preferred language, otherwise handle other languages or let user choose
        transcript = transcript_list.find_transcript(["en"])
        # transcript is a Transcript object; .fetch() returns a list of TranscriptSegment
        transcript_data = transcript.fetch()
        # Each item has .text, .start, .duration
        text = " ".join([item.text for item in transcript_data])
        return text
    
    except TranscriptsDisabled:
        st.error("Transcripts are disabled for this video.")
    except NoTranscriptFound:
        st.error("No transcript found for this video.")
    except VideoUnavailable:
        st.error("The video is unavailable.")
    except CouldNotRetrieveTranscript:
        st.error("Could not retrieve transcript.")
    except Exception as e:
        st.error(f"Unexpected error occurred: {e}")


#get the text and put inside a file!
def save_trancript_to_file(text, filename="transcript.txt"):
    with open(filename, "w", encoding="utf-8") as f:
        f.write(text)

#streamlit app
st.title("AI Powered YouTube Chatbot")
st.write("Enter a YouTube video URL to chat with its content.")

video_url = st.text_input("YouTube Video URL") #getting the users input

if st.button("Process Video"):
    if video_url:
        transcript_text = get_youtube_transcript(video_url) #from the fucntion we created
        if transcript_text:
            save_trancript_to_file(transcript_text) #saving

            # building the rag

            #1. loading the saved file
            loader = TextLoader("transcript.txt", encoding="utf-8")
            documents = loader.load()

            splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            docs = splitter.split_documents(documents) #splitting the doc into chunks

            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
                )

            vectorstore = FAISS.from_documents(docs, embeddings) #vector store
            retriever = vectorstore.as_retriever() #retriever

            qa_chain = RetrievalQA.from_chain_type(
                llm = ChatGroq(
                    api_key=os.getenv("GROQ_API_KEY"),
                    model="mixtral-8x7b-32768"
                    ),
                retriever=retriever,
            )

            st.session_state['qa_chain'] = qa_chain
            st.success("Video processed successfully! You can now ask questions about the video.")
        else:
            st.error("Please enter a valid YouTube video URL.")


if 'qa_chain' in st.session_state:
    user_question = st.text_input("Ask a question about the video:")
    if user_question:
        answer = qa_chain.run(user_question)
        st.write("Answer:", answer)
    else:
        st.error("Please enter a question.")




