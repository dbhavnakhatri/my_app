# # # app.py
# # import streamlit as st
# # from transformers import AutoModelForCausalLM, AutoTokenizer
# # import torch
# #
# # st.set_page_config(page_title="💬 Hugging Face Chatbot", page_icon="🤖")
# #
# # st.title("🤖 Chatbot with Hugging Face")
# #
# #
# # # Cache model loading to avoid reloading every run
# # @st.cache_resource
# # def load_model():
# #     model_name = "microsoft/DialoGPT-medium"
# #     tokenizer = AutoTokenizer.from_pretrained(model_name)
# #     model = AutoModelForCausalLM.from_pretrained(model_name)
# #     device = "cuda" if torch.cuda.is_available() else "cpu"
# #     model.to(device)
# #     return tokenizer, model, device
# #
# #
# # tokenizer, model, device = load_model()
# #
# # # Initialize session state for conversation history
# # if "history" not in st.session_state:
# #     st.session_state.history = []
# #
# # # User input
# # user_input = st.text_input("You:", key="input_text")
# #
# # if st.button("Send") and user_input.strip():
# #     # Encode user input + end-of-sentence token
# #     new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors="pt").to(device)
# #
# #     # Include previous chat history
# #     if st.session_state.history:
# #         bot_input_ids = torch.cat(st.session_state.history + [new_input_ids], dim=-1)
# #     else:
# #         bot_input_ids = new_input_ids
# #
# #     # Generate response
# #     chat_history_ids = model.generate(
# #         bot_input_ids,
# #         max_length=1000,
# #         pad_token_id=tokenizer.eos_token_id,
# #         do_sample=True,
# #         top_k=50,
# #         top_p=0.95
# #     )
# #
# #     # Decode response
# #     bot_response = tokenizer.decode(chat_history_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)
# #
# #     # Update history
# #     st.session_state.history.append(new_input_ids)
# #     st.session_state.history.append(chat_history_ids[:, bot_input_ids.shape[-1]:])
# #
# #     st.text(f"Bot: {bot_response}")
# #
# # # Optional: Reset conversation
# # if st.button("Reset Chat"):
# #     st.session_state.history = []
# #     st.experimental_rerun()
#
#
#
#
# # app.py
# import streamlit as st
# from transformers import AutoModelForCausalLM, AutoTokenizer
# import torch
#
# st.set_page_config(page_title="💬 Hugging Face Chatbot", page_icon="🤖")
#
# st.title("🤖 Chatbot with Hugging Face")
#
# # Cache model loading to avoid reloading every run
# @st.cache_resource
# def load_model():
#     model_name = "microsoft/DialoGPT-medium"
#     tokenizer = AutoTokenizer.from_pretrained(model_name)
#     model = AutoModelForCausalLM.from_pretrained(model_name)
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     model.to(device)
#     return tokenizer, model, device
#
# tokenizer, model, device = load_model()
#
# # Initialize session state for conversation history
# if "history" not in st.session_state:
#     st.session_state.history = []
#
# # User input
# user_input = st.text_input("You:", key="input_text")
#
# if st.button("Send") and user_input.strip():
#     # Encode user input + end-of-sentence token
#     new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors="pt").to(device)
#
#     # Include previous chat history
#     if st.session_state.history:
#         bot_input_ids = torch.cat(st.session_state.history + [new_input_ids], dim=-1)
#     else:
#         bot_input_ids = new_input_ids
#
#     # Generate response
#     chat_history_ids = model.generate(
#         bot_input_ids,
#         max_length=1000,
#         pad_token_id=tokenizer.eos_token_id,
#         do_sample=True,
#         top_k=50,
#         top_p=0.95
#     )
#
#     # Decode response
#     bot_response = tokenizer.decode(chat_history_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)
#
#     # Update history
#     st.session_state.history.append(new_input_ids)
#     st.session_state.history.append(chat_history_ids[:, bot_input_ids.shape[-1]:])
#
#     st.text(f"Bot: {bot_response}")
#
# # Optional: Reset conversation (Streamlit latest compatible)
# if st.button("Reset Chat"):
#     st.session_state.history = []
#
#     # Clear input box safely
#     if "input_text" in st.session_state:
#         st.session_state["input_text"] = ""



# app.py
from transformers import AutoModelForCausalLM, AutoTokenizer
import streamlit as st
import torch

st.set_page_config(page_title="💬 Hugging Face Chatbot", page_icon="🤖")

st.title("🤖 Chatbot with Hugging Face")

# Cache model loading to avoid reloading every run
@st.cache_resource
def load_model():
    model_name = "microsoft/DialoGPT-medium"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, device

tokenizer, model, device = load_model()

# Initialize session state for conversation history
if "history" not in st.session_state:
    st.session_state.history = []

# Define the callback function to reset the conversation
def reset_conversation():
    st.session_state.history = []
    # Also, reset the input text
    if "input_text" in st.session_state:
        st.session_state.input_text = ""

# User input
user_input = st.text_input("You:", key="input_text")

if st.button("Send") and user_input.strip():
    # Encode user input + end-of-sentence token
    new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors="pt").to(device)

    # Include previous chat history
    if st.session_state.history:
        bot_input_ids = torch.cat(st.session_state.history + [new_input_ids], dim=-1)
    else:
        bot_input_ids = new_input_ids

    # Generate response
    chat_history_ids = model.generate(
        bot_input_ids,
        max_length=1000,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True,
        top_k=50,
        top_p=0.95
    )

    # Decode response
    bot_response = tokenizer.decode(chat_history_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)

    # Update history
    st.session_state.history.append(new_input_ids)
    st.session_state.history.append(chat_history_ids[:, bot_input_ids.shape[-1]:])

    st.text(f"Bot: {bot_response}")

# Optional: Reset conversation using a callback
st.button("Reset Chat", on_click=reset_conversation)