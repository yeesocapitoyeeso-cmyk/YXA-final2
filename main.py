from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from rapidfuzz import process
from pymongo import MongoClient
from pymongo.server_api import ServerApi
from sentence_transformers import SentenceTransformer, util
import datetime, json, os, random, nltk
from nltk.corpus import wordnet

# 📦 Setup NLTK resources
nltk.download('wordnet')
nltk.download('omw-1.4')

# 🌐 MongoDB Connection
uri = "mongodb+srv://yeesocapito:yeesocapito123@cluster0.otrwe3z.mongodb.net/?retryWrites=true&w=majority"
client = MongoClient(uri, server_api=ServerApi('1'))
db = client["yxa_database"]  # ✅ Create (or use) database
logs_collection = db["logs"]  # ✅ Create (or use) collection

try:
    client.admin.command('ping')
    print("✅ Pinged your MongoDB cluster successfully!")
except Exception as e:
    print("❌ MongoDB connection failed:", e)

# 🚀 Initialize FastAPI
app = FastAPI(title="YXA Campus Chatbot API")

# ✅ Allow Flutter access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Input Model
class ChatRequest(BaseModel):
    message: str


# 🎓 Campus Data
campus_qa = [
    {
        "keywords": ["what time does class start", "when does school begin", "start of class"],
        "answers": [
            "Classes start at 8:00 AM every weekday.",
            "Our morning bell rings at 8:00 AM sharp!",
            "YXA classes begin bright and early at 8:00 AM 🌞"
        ]
    },
    {
        "keywords": ["when is lunch", "lunch schedule", "when do we eat"],
        "answers": [
            "Lunch starts at 12:00 PM — don’t miss it!",
            "We eat lunch at noon 🍽️",
            "You can grab lunch by 12:00 PM at the cafeteria!"
        ]
    },
    {
        "keywords": ["flag ceremony", "what time is the flag ceremony"],
        "answers": [
            "The flag ceremony starts at 7:30 AM 🇵🇭",
            "We start the day with our flag ceremony at 7:30 AM."
        ]
    },
    {
        "keywords": ["when is dismissal", "school ends", "end of class"],
        "answers": [
            "School dismissal is at 5:00 PM.",
            "Classes end at 5 PM — time to go home! 🏠"
        ]
    },
    {
        "keywords": ["library", "library hours", "library schedule"],
        "answers": [
            "The library is open from 8 AM to 8 PM on weekdays, and 9 AM to 5 PM on weekends 📚"
        ]
    },
    {
        "keywords": ["cafeteria", "menu", "food", "today's lunch"],
        "answers": [
            "Today the cafeteria serves pasta, chicken adobo, and vegetable salad 🥗",
            "On the menu today: pasta, adobo, and some fresh salad!"
        ]
    },
    {
        "keywords": ["hello", "good morning", "hi", "hey", "good afternoon"],
        "answers": [
            "Hey there! Welcome to YXA School 😊 How can I help you today?",
            "Hi! Glad you stopped by. What would you like to know about YXA?",
            "Hello! How can I assist you today?"
        ]
    },
    {
        "keywords": ["thank you", "thanks", "thankyou"],
        "answers": [
            "You're welcome! Anything else you’d like to know?",
            "No problem! 😊 Need help with something else?",
            "You're very welcome — happy to help!"
        ]
    }
]

# 🧠 Small talk
small_talk = {
    "how are you": ["I'm doing great, thanks for asking!", "Feeling awesome and ready to help! 😄"],
    "what’s up": ["Not much — just helping students like you!", "All good here! How about you?"],
    "who are you": ["I'm YXA Campus Bot, your friendly school assistant 🤖"],
}

for phrase, replies in small_talk.items():
    campus_qa.append({"keywords": [phrase], "answers": replies})


# 🔍 Expand keywords with synonyms
def expand_keywords(base_words):
    expanded = set(base_words)
    for word in base_words:
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                expanded.add(lemma.name().replace('_', ' '))
    return list(expanded)


for qa in campus_qa:
    qa["keywords"] = expand_keywords(qa["keywords"])

# 🧠 Load Sentence Transformer
model = SentenceTransformer('paraphrase-MiniLM-L6-v2')
all_phrases = [kw for qa in campus_qa for kw in qa["keywords"]]

# 🧾 Chat memory
LOG_FILE = "chat_logs.json"
chat_history = []
last_topic = None


# ✏️ Typo correction
def correct_phrase(user_message: str):
    result = process.extractOne(user_message, all_phrases)
    if result:
        corrected, score = result[0], result[1]
        if score > 80:
            return corrected
    return user_message


# 💬 Semantic matching
def get_best_match(user_message: str):
    user_message = correct_phrase(user_message)
    user_emb = model.encode(user_message, convert_to_tensor=True)

    best_score, best_answer = -1, "Sorry, I didn’t quite get that. Could you rephrase?"

    for qa in campus_qa:
        for kw in qa["keywords"]:
            kw_emb = model.encode(kw, convert_to_tensor=True)
            score = util.pytorch_cos_sim(user_emb, kw_emb).item()
            if score > best_score:
                best_score, best_answer = score, random.choice(qa["answers"])

    return best_answer, best_score


# 🗂️ Log interactions
def log_interaction(user_message, bot_reply, matched_keywords, score):
    entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "user_message": user_message,
        "bot_reply": bot_reply,
        "matched_keywords": matched_keywords,
        "score": score,
    }

    # 🟢 Save to JSON file (for local debugging)
    data = []
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError:
            data = []

    data.append(entry)
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    # 🟢 Save to MongoDB Atlas
    try:
        logs_collection.insert_one(entry)
    except Exception as e:
        print("⚠️ Failed to log to MongoDB:", e)


# 🌐 ROUTES
@app.get("/")
def home():
    return {"message": "🤖 YXA Campus Chatbot is running successfully!"}


@app.post("/chat")
async def chat(request: ChatRequest):
    global last_topic
    user_message = request.message.strip().lower()
    chat_history.append({"user": user_message})

    try:
        if "weekend" in user_message and last_topic == "library":
            bot_reply = "On weekends, the library is open from 9 AM to 5 PM."
            score = 1.0
        else:
            bot_reply, score = get_best_match(user_message)

        if score < 0.5:
            bot_reply = "Hmm, I’m not sure about that. Could you clarify your question?"

        for qa in campus_qa:
            if any(k in user_message for k in qa["keywords"]):
                last_topic = qa["keywords"][0]
                break

        log_interaction(user_message, bot_reply, "semantic", score)
        chat_history.append({"bot": bot_reply})

        if len(chat_history) > 12:
            chat_history.pop(0)

        # ✅ FIXED HERE — changed from "response" → "reply"
        return {"reply": bot_reply, "history": chat_history[-6:]}

    except Exception as e:
        return {"reply": f"Error: {str(e)}"}


@app.get("/unknown")
def find_unknown_questions():
    if not os.path.exists(LOG_FILE):
        return {"unknown_questions": []}
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    unknowns = [d["user_message"] for d in data if "didn’t quite get" in d["bot_reply"] or "not sure" in d["bot_reply"]]
    return {"unknown_questions": unknowns[-10:]}
