import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/score_chat_file"

st.title("💊 Drug Suspiciousness Detector (Chat File)")

uploaded_file = st.file_uploader("Upload WhatsApp (.txt) or Telegram (.json) chat export")

if uploaded_file and st.button("Analyze Chat File"):
    with st.spinner("Analyzing..."):
        files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
        response = requests.post(API_URL, files=files)

        if response.status_code == 200:
            results = response.json()

            st.success("Analysis Complete ✅")

            for user, data in results.items():
                st.subheader(f"User: {user}")
                st.write(f"Suspicion Score: {data['score']:.4f}")
                st.write(f"Suspicion Percentage: {data['percentage']:.2f}%")
                st.write(f"Classification: **{data['label']}**")

                with st.expander("See per-message details"):
                    for msg in data["details"]:
                        st.write(f"Message: {msg['sentence']}")
                        st.write(f"Masked Word: {msg['masked_word']}")
                        st.write(f"Suspicion Prob: {msg['combined_probs'][1]:.4f}")
                        st.write(f"Used Part2: {msg['used_part2']}")
                        st.markdown("---")

        else:
            st.error(f"API request failed: {response.status_code} {response.text}")
