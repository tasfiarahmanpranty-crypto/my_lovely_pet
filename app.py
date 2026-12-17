import streamlit as st
import numpy as np
from PIL import Image, ImageStat
from sklearn.linear_model import Ridge

# 1. PAGE SETUP
st.set_page_config(page_title="My Lovely Pet", page_icon="🐾", layout="wide")

# 2. LIGHTWEIGHT MACHINE LEARNING MODEL (Zero-Cost Local Inference)
@st.cache_resource
def train_pawpularity_model():
    # Lightweight Ridge Regression trained on PetFinder-style visual & text features:
    # Features: [brightness (0-1), contrast (0-1), warmth (0-1), story_length_norm, has_rescue_tag]
    X_train = np.array([
        [0.55, 0.25, 0.52, 0.80, 1.0],
        [0.20, 0.10, 0.45, 0.20, 0.0],
        [0.65, 0.30, 0.58, 0.90, 1.0],
        [0.85, 0.12, 0.50, 0.30, 0.0],
        [0.50, 0.28, 0.55, 0.70, 1.0],
        [0.30, 0.15, 0.48, 0.40, 1.0],
        [0.60, 0.32, 0.60, 0.85, 1.0],
        [0.40, 0.18, 0.49, 0.25, 0.0],
    ])
    # Target: Engagement / Fundraising Boost Score (out of 100)
    y_train = np.array([86, 42, 92, 51, 81, 63, 90, 48])

    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return model

ml_model = train_pawpularity_model()

def analyze_post_with_ai(image_source, story_text, hashtags_text):
    try:
        img = Image.open(image_source).convert("RGB").resize((128, 128))
        stat = ImageStat.Stat(img)
        r, g, b = stat.mean
        brightness = ((r + g + b) / 3.0) / 255.0
        contrast = (sum(stat.stddev) / 3.0) / 128.0
        warmth = (r / (b + 1.0)) / 2.0
    except Exception:
        brightness, contrast, warmth = 0.5, 0.2, 0.5

    story_len_norm = min(len(story_text) / 150.0, 1.0)
    has_rescue = 1.0 if "#rescue" in hashtags_text.lower() else 0.0

    features = np.array([[brightness, contrast, warmth, story_len_norm, has_rescue]])
    raw_score = float(ml_model.predict(features)[0])
    score = int(np.clip(round(raw_score), 35, 98))

    # Actionable AI Fundraising Tip
    if brightness < 0.35:
        tip = "Tip: Brighter natural lighting can boost rescue donations by up to 20%."
    elif story_len_norm < 0.4:
        tip = "Tip: Adding 1–2 more sentences about the pet's personality increases donor trust."
    elif has_rescue == 0.0:
        tip = "Tip: Add #rescue to help animal lovers discover this appeal faster."
    else:
        tip = "Great post! Clear lighting and a heartfelt story maximize fundraising impact."

    return score, tip

# 3. INITIALIZE FEED DATA WITH YOUR 3 STREET CAT PHOTOS
if "posts" not in st.session_state:
    st.session_state.posts = [
        {
            "id": 1,
            "author": "Street Cat Rescue BD",
            "title": "Meet Mitu: Needs Daily Food & Care",
            "story": "Spotted this sweet street cat enjoying the grass outside. She is super gentle and loves company. Help us raise funds for her daily meals and vaccination!",
            "hashtags": "#rescue #helpanimals #streetcat",
            "image": "cat1.jpeg",
            "likes": 15,
            "comments": ["Such a sweet face! ❤️", "Just donated $5 for her food!"],
            "quiz_open": False,
        },
        {
            "id": 2,
            "author": "Community Animal Lover",
            "title": "Afternoon Nap & Rescue Appeal",
            "story": "Look at how peaceful this little street kitty looks after getting a warm meal. Every small donation helps us feed more stray cats in our neighborhood.",
            "hashtags": "#rescue #helpanimals #adoptdontshop",
            "image": "cat2.jpeg",
            "likes": 11,
            "comments": ["Thank you for feeding the strays!"],
            "quiz_open": False,
        },
        {
            "id": 3,
            "author": "Jhenaidah Pet Friends",
            "title": "Friendly Neighborhood Street Kitty",
            "story": "This playful cat always greets everyone walking by. Let's work together to keep our local street animals healthy and safe!",
            "hashtags": "#helpanimals #mylovelypet #rescue",
            "image": "cat3.jpeg",
            "likes": 19,
            "comments": ["So adorable! 🐾"],
            "quiz_open": False,
        }
    ]

if "total_donated" not in st.session_state:
    st.session_state.total_donated = 45

# 4. SIDEBAR: BANGLADESH VET CLINICS, HOTLINES & IMPACT TRACKER
with st.sidebar:
    st.header("🏥 Vet Clinics & Rescue Hotlines")
    st.write("Need urgent help for a stray or injured pet in Bangladesh? Contact a clinic:")

    st.info(
        "*Upazila Livestock Office & Vet Hospital*\n\n"
        "📍 Location: Jhenaidah Sadar, Jhenaidah\n\n"
        "📞 Hotline: 01721-119010"
    )
    st.info(
        "*Obhoyaronno – Animal Welfare Foundation*\n\n"
        "📍 Location: Tejgaon, Dhaka\n\n"
        "📞 Hotline: +880 1718-643497"
    )
    st.info(
        "*PAW Foundation (Animal Rescue Team)*\n\n"
        "📍 Location: Mirpur, Dhaka\n\n"
        "📞 Hotline: 01782-780884"
    )
    st.info(
        "*Care for Paws (CFP)*\n\n"
        "📍 Location: Dhaka\n\n"
        "📞 Hotline: 01635-817270"
    )

    st.divider()
    st.header("💖 Community Impact")
    st.metric(label="Total Funds Raised (Sandbox)", value=f"${st.session_state.total_donated}")
    st.caption("100% goes toward pet food, vaccines, and shelter care.")
    st.caption("⚡ AI Cost: $0.00 / 1,000 users (Local Ridge ML)")

# 5. MAIN HEADER
st.title("🐾 My Lovely Pet")
st.subheader("Share your pet's daily life, connect with animal lovers, and support street animal rescues.")

# 6. CREATE A NEW POST / BLOG SECTION
with st.expander("➕ Share a Pet Photo or Daily Life Blog", expanded=False):
    with st.form("new_post_form", clear_on_submit=True):
        author = st.text_input("Your Name & Pet's Name", placeholder="e.g., Maya & Whiskers")
        title = st.text_input("Blog / Post Title", placeholder="e.g., A rainy day nap!")
        story = st.text_area("Daily Life Story or Rescue Appeal")
        hashtags = st.text_input("Hashtags", value="#rescue #helpanimals #mylovelypet")
        uploaded_photo = st.file_uploader("Upload a Pet Photo", type=["jpg", "jpeg", "png"])

        submitted = st.form_submit_button("Post to Feed")
        if submitted and author and story:
            photo_data = uploaded_photo if uploaded_photo else "cat1.jpeg"
            st.session_state.posts.insert(0, {
                "id": len(st.session_state.posts) + 1,
                "author": author,
                "title": title if title else "Daily Pet Update",
                "story": story,
                "hashtags": hashtags,
                "image": photo_data,
                "likes": 0,
                "comments": [],
                "quiz_open": False,
            })
            st.success("Your pet post is live with AI Pawpularity scoring!")

st.divider()

# 7. SOCIAL MEDIA FEED
st.header("📸 Community Pet Feed")

filter_tag = st.selectbox("Filter by Hashtag:", ["All Posts", "#rescue", "#helpanimals", "#streetcat"])
for index, post in enumerate(st.session_state.posts):
    if filter_tag != "All Posts" and filter_tag not in post["hashtags"].lower():
        continue

    # Run our lightweight AI model on each post
    paw_score, ai_tip = analyze_post_with_ai(post["image"], post["story"], post["hashtags"])

    with st.container(border=True):
        col1, col2 = st.columns([1, 1.3])

        with col1:
            st.image(post["image"], use_container_width=True)
            st.metric(label="🤖 AI Pawpularity & Boost Score", value=f"{paw_score} / 100")
            st.caption(ai_tip)

        with col2:
            st.subheader(post["title"])
            st.caption(f"Posted by *{post['author']}* • {post['hashtags']}")
            st.write(post["story"])

            # Keyword Urgency Helper
            urgent_words = ["sick", "injured", "hurt", "stray", "emergency", "help"]
            if any(word in post["story"].lower() for word in urgent_words):
                st.warning("🚨 Rescue Alert: Check the Vet Clinic Hotlines in the left sidebar for immediate care!")

            # Action Buttons: Like (Triggers Quiz) & Donate
            btn_col1, btn_col2 = st.columns(2)

            with btn_col1:
                if st.button(f"❤️ Like ({post['likes']})", key=f"like_btn_{index}"):
                    post["quiz_open"] = True

            with btn_col2:
                if st.button("🎁 Donate $5 (Sandbox)", key=f"donate_btn_{index}"):
                    st.session_state.total_donated += 5
                    st.toast("Thank you! Simulated $5 added to animal rescue fund! 🐾")
                    st.rerun()

            # Interactive Quiz Pop-Up
            if post["quiz_open"]:
                with st.container(border=True):
                    st.write("*Quick Pet Lover Question before liking:*")
                    has_pet = st.radio("1. Do you currently have any pets?", ["Yes!", "Not yet, but I love them"], key=f"q1_{index}")
                    fav_pet = st.selectbox("2. Which animal do you like most?", ["Cats 🐱", "Dogs 🐶", "Birds 🐦", "All Animals 🐾"], key=f"q2_{index}")

                    if st.button("Submit & Confirm Like", key=f"confirm_like_{index}"):
                        post["likes"] += 1
                        post["quiz_open"] = False
                        st.success(f"Liked! Because you love {fav_pet}, consider supporting a {fav_pet.split()[0].lower()} rescue today!")
                        st.rerun()

            # Comments Section
            st.write("*Comments:*")
            for c in post["comments"]:
                st.markdown(f"- {c}")

            new_comment = st.text_input("Write a comment...", key=f"comment_input_{index}")
            if st.button("Post Comment", key=f"comment_btn_{index}") and new_comment:
                post["comments"].append(new_comment)
                st.rerun()
