# Importing modules
import numpy as np
import streamlit as st
import cv2
import pandas as pd
from collections import Counter
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D

# ===================== LOAD CSV =====================
df = pd.read_csv("muse_v3.csv")

df['link'] = df['lastfm_url']
df['name'] = df['track']
df['emotional'] = df['number_of_emotion_tags']
df['pleasant'] = df['valence_tags']

df = df[['name','emotional','pleasant','link','artist']]
df = df.sort_values(by=["emotional", "pleasant"])

df_sad = df[:18000]
df_fear = df[18000:36000]
df_angry = df[36000:54000]
df_neutral = df[54000:72000]
df_happy = df[72000:]

# ===================== FUNCTIONS =====================
def fun(emotions):
    data = pd.DataFrame()

    if len(emotions) == 1:
        v = emotions[0]
        if v == 'Neutral':
            data = df_neutral.sample(n=30)
        elif v == 'Angry':
            data = df_angry.sample(n=30)
        elif v == 'Fearful':
            data = df_fear.sample(n=30)
        elif v == 'Happy':
            data = df_happy.sample(n=30)
        else:
            data = df_sad.sample(n=30)
    else:
        for v in emotions:
            if v == 'Neutral':
                data = pd.concat([data, df_neutral.sample(n=10)])
            elif v == 'Angry':
                data = pd.concat([data, df_angry.sample(n=10)])
            elif v == 'Fearful':
                data = pd.concat([data, df_fear.sample(n=10)])
            elif v == 'Happy':
                data = pd.concat([data, df_happy.sample(n=10)])
            else:
                data = pd.concat([data, df_sad.sample(n=10)])

    return data


def pre(l):
    counts = Counter(l)
    return [x for x, _ in counts.most_common()]

# ===================== MODEL =====================
model = Sequential()
model.add(Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)))
model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

model.add(Conv2D(128, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))
model.add(Conv2D(128, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

model.add(Dropout(0.25))
model.add(Flatten())
model.add(Dense(1024, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(7, activation='softmax'))

# ✅ Load weights (same folder)
model.load_weights("model.h5")

emotion_dict = {
    0: "Angry",
    1: "Disgusted",
    2: "Fearful",
    3: "Happy",
    4: "Neutral",
    5: "Sad",
    6: "Surprised"
}

# ===================== FACE DETECTION =====================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ===================== UI =====================
st.markdown("<h2 style='text-align:center;'>Emotion Based Music Recommendation 🎵</h2>", unsafe_allow_html=True)

if st.button("SCAN EMOTION"):

    cap = cv2.VideoCapture(0)
    emotion_list = []
    count = 0

    stframe = st.empty()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        count += 1

        for (x, y, w, h) in faces:
            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (48,48))
            roi = np.reshape(roi, (1,48,48,1))

            pred = model.predict(roi)
            label = emotion_dict[np.argmax(pred)]

            emotion_list.append(label)

            cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)
            cv2.putText(frame,label,(x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)

        # ✅ Show inside Streamlit
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        stframe.image(frame, channels="RGB")

        if count > 20:
            break

    cap.release()

    final_emotions = pre(emotion_list)
    st.success(f"Detected Emotions: {final_emotions}")

    result_df = fun(final_emotions)

    st.subheader("🎵 Recommended Songs")

    for _, row in result_df.head(20).iterrows():
        st.markdown(f"[{row['name']}]({row['link']}) - {row['artist']}")