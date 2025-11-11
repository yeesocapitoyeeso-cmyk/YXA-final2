import warnings
warnings.filterwarnings("ignore", message="Core Pydantic V1 functionality isn't compatible with Python 3.14 or greater.")

from fastapi import FastAPI, Request, HTTPException, status, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from fastapi.middleware.cors import CORSMiddleware
from pymongo import MongoClient
from pymongo.server_api import ServerApi
from sentence_transformers import SentenceTransformer, util
import datetime, json, random, asyncio, uuid, re
from typing import Optional, List, Dict
import nltk
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from bson import ObjectId

# ==================== RATE LIMITING ====================
limiter = Limiter(key_func=get_remote_address)

# Optional Ollama (Mistral)
try:
    import ollama
    OLLAMA_AVAILABLE = True
except Exception:
    OLLAMA_AVAILABLE = False

# NLTK downloads
try:
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
    from nltk.corpus import wordnet
    WORDNET_AVAILABLE = True
except Exception:
    WORDNET_AVAILABLE = False

# ---------- MongoDB setup ----------
MONGO_CONNECTED = False
try:
    uri = "mongodb+srv://yeesocapito:yeesocapito123@cluster0.otrwe3z.mongodb.net/?retryWrites=true&w=majority"
    client = MongoClient(uri, server_api=ServerApi('1'))
    db = client["yxa_database"]
    logs_collection = db["logs"]
    knowledge_collection = db["knowledge_base"]
    sessions_collection = db["user_sessions"]
    flags_collection = db["flagged_messages"]
    client.admin.command('ping')
    MONGO_CONNECTED = True
    print("✅ MongoDB connected.")
except Exception as e:
    print("❌ MongoDB error:", e)

# In-memory user session tracker (for debug)
user_sessions: Dict[str, Dict] = {}

# ---------- FastAPI ----------
app = FastAPI(title="YXA Interactive AI Backend Full")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== IMPROVED MODELS WITH VALIDATION ====================
class ChatRequest(BaseModel):
    message: Optional[str] = Field(default="", min_length=1, max_length=1000)
    tone: Optional[str] = Field(default="friendly", regex="^(friendly|professional|casual)$")
    session_id: Optional[str] = Field(default=None, max_length=100)
    
    @validator('message')
    def message_cannot_be_empty(cls, v):
        if v and not v.strip():
            raise ValueError('Message cannot be empty or just whitespace')
        return v.strip() if v else v

class AdminLoginRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    password: str = Field(..., min_length=3, max_length=100)

class FAQRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=500)
    answer: str = Field(..., min_length=10, max_length=2000)
    
    @validator('question')
    def validate_question(cls, v):
        if len(v.strip()) < 5:
            raise ValueError('Question must be at least 5 characters long')
        if re.search(r'[<>{}]', v):  # Basic XSS prevention
            raise ValueError('Question contains invalid characters')
        return v.strip()

class FlagMessageRequest(BaseModel):
    message_id: str = Field(..., min_length=1, max_length=100)
    reason: str = Field(..., min_length=5, max_length=500)
    user_message: str = Field(..., min_length=1, max_length=1000)
    bot_reply: str = Field(..., min_length=1, max_length=2000)

# ==================== SESSION PERSISTENCE ====================
async def save_session_to_db(session_id: str, session_data: Dict):
    """Save session to MongoDB for persistence"""
    try:
        if MONGO_CONNECTED:
            await asyncio.to_thread(
                sessions_collection.update_one(
                    {"session_id": session_id},
                    {"$set": {
                        **session_data,
                        "last_activity": datetime.datetime.now().isoformat(),
                        "updated_at": datetime.datetime.now().isoformat()
                    }},
                    upsert=True
                )
            )
        # Keep in-memory copy for debug
        user_sessions[session_id] = session_data
    except Exception as e:
        print(f"❌ Session save error: {e}")

async def load_session_from_db(session_id: str) -> Optional[Dict]:
    """Load session from MongoDB"""
    try:
        if MONGO_CONNECTED:
            session = await asyncio.to_thread(
                sessions_collection.find_one, 
                {"session_id": session_id}
            )
            if session:
                # Remove MongoDB _id before returning
                session.pop('_id', None)
                return session
    except Exception as e:
        print(f"❌ Session load error: {e}")
    return user_sessions.get(session_id)

async def get_or_create_session(session_id: str) -> Dict:
    """Get existing session or create new one with persistence"""
    # Try to load from MongoDB first
    session = await load_session_from_db(session_id)
    
    if not session:
        # Create new session
        session = {
            "session_id": session_id,
            "history": [],
            "message_count": 0,
            "has_greeted": False,
            "used_responses": {},
            "created_at": datetime.datetime.now().isoformat()
        }
        print(f"🆕 New session created: {session_id}")
        await save_session_to_db(session_id, session)
    else:
        print(f"🔄 Session loaded from DB: {session_id}")
    
    return session

# ==================== IMPROVED ERROR HANDLING ====================
class CustomHTTPException(HTTPException):
    def __init__(self, status_code: int, detail: str, error_code: str = None):
        super().__init__(
            status_code=status_code,
            detail={
                "error": detail,
                "error_code": error_code or f"ERR_{status_code}",
                "timestamp": datetime.datetime.now().isoformat()
            }
        )

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler for consistent error responses"""
    print(f"❌ Unhandled error: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "error_code": "ERR_500",
            "timestamp": datetime.datetime.now().isoformat()
        }
    )

# ==================== KNOWLEDGE BASE ====================
campus_qa = [
    {
        "keywords": ["lunch", "lunch time", "what time lunch", "when lunch", "eat lunch", "lunch schedule", "lunch hour", "meal time", "food time"],
        "answers": ["Lunch is served from 11:00 AM to 1:30 PM in the cafeteria. The cafeteria is open from 7:30 AM to 6:00 PM."]
    },
    {
        "keywords": ["library", "library hours", "library time", "library open", "library close", "library schedule", "borrow book", "study area"],
        "answers": ["Library hours: 8 AM–8 PM weekdays, 9 AM–5 PM weekends."]
    },
    {
        "keywords": ["class end", "dismissal", "class time end", "when class will end", "what time class end",],
        "answers": ["Classes end at 5:00 PM every weekday."]
    },
    {
        "keywords": ["class", "class schedule", "class time", "when class", "what time class", "school time"],
        "answers": ["Classes start at 8:00 AM every weekday."]
    },
    {
        "keywords": ["cafeteria", "canteen", "food", "snack", "eat", "drink"],
        "answers": ["Cafeteria is open from 7:30 AM to 6:00 PM."]
    },
    {
        "keywords": ["flag ceremony", "flag", "ceremony", "national anthem", "morning ceremony"],
        "answers": ["The flag ceremony starts at 7:30 AM."]
    },
    {
        "keywords": ["history", "college history", "founder", "when founded", "established", "origin"],
        "answers": ["Founded in 1919 by Dean Conrado Benitez and Francisca Tirona Benitez."]
    },
    {
        "keywords": ["mission", "vision", "purpose", "goal", "why exist"],
        "answers": ["To foster a supportive, inclusive, safe, and positive learning environment."]
    },
    {
        "keywords": ["strands", "strand", "tracks", "track", "senior high", "shs", "what strands", "what are the strands", "strands offered", "academic tracks", "what tracks"],
        "answers": [
            "PWC offers these Senior High School strands:\n\nACADEMIC TRACK: STEM, ABM, HUMSS\nTVL TRACK: ICT, Art & Design, Home Economics, Tourism Management",
            "For Senior High School, PWC has:\n• Academic Track: STEM, ABM, HUMSS\n• TVL Track: ICT, Art & Design, Home Economics, Tourism Management",
            "Our SHS strands include:\n Academic: STEM, ABM, HUMSS\n TVL: ICT, Art & Design, Home Economics, Tourism Management"
        ]
    },
    {
        "keywords": ["stem", "science technology engineering mathematics", "science and technology"],
        "answers": ["STEM strand focuses on Science, Technology, Engineering, and Mathematics. Perfect for students interested in engineering, medicine, IT, and science-related courses!"]
    },
    {
        "keywords": ["abm", "accountancy business management", "business", "accountancy"],
        "answers": ["ABM strand covers Accountancy, Business, and Management. Great for future entrepreneurs, accountants, and business leaders!"]
    },
    {
        "keywords": ["humss", "humanities social sciences", "humanities", "social sciences"],
        "answers": ["HUMSS strand focuses on Humanities and Social Sciences. Ideal for students interested in law, education, psychology, and social sciences!"]
    },
    {
        "keywords": ["tvl", "technical vocational livelihood", "technical", "vocational"],
        "answers": ["TVL track offers hands-on skills in: ICT, Art & Design, Home Economics, and Tourism Management programs."]
    },
    {
        "keywords": ["ict", "information technology", "computer", "programming", "animation"],
        "answers": ["ICT strand covers Information and Communications Technology including programming, animation, and computer skills."]
    },
    {
        "keywords": ["art and design", "art & design", "art", "design", "arts"],
        "answers": ["Art & Design strand focuses on creative arts, visual design, and artistic skills development."]
    },
    {
        "keywords": ["home economics", "home room economic", "cooking", "baking", "culinary"],
        "answers": ["Home Economics strand covers culinary arts, baking, food services, and hospitality management."]
    },
    {
        "keywords": ["tourism management", "tourism", "travel", "hospitality", "tour guide"],
        "answers": ["Tourism Management strand prepares students for careers in travel, hospitality, tour operations, and tourism services."]
    }
]

# ---------- Small Talk ----------
small_talk_responses = {
    "greetings": {
        "patterns": ["hi", "hello", "hey", "good morning", "good afternoon", "good evening"],
        "responses": [
            "Hello! I'm YXA, your campus assistant! How can I help you today? 😊",
            "Hi there! Ready to explore campus life? What would you like to know?",
            "Hey! Great to see you! Ask me about classes, library, cafeteria, or campus history!",
            "Good day! I'm here to help with all things campus-related. What's on your mind?"
        ]
    },
    "how_are_you": {
        "patterns": ["how are you", "how do you do", "how's it going", "what's up"],
        "responses": [
            "I'm doing great! Ready to help you with campus information!",
            "I'm wonderful! Excited to assist you with your questions!",
            "Doing awesome! What can I help you learn about our campus today?",
            "I'm fantastic! Always happy to help students like you! 😊"
        ]
    },
    "thanks": {
        "patterns": ["thank you", "thanks", "thank you so much", "appreciate it"],
        "responses": [
            "You're very welcome! Is there anything else you'd like to know?",
            "My pleasure! Happy to help with any other campus questions!",
            "You're welcome! Don't hesitate to ask if you need more information!",
            "Anytime! I'm here whenever you have questions about campus life! 😊"
        ]
    },
    "goodbye": {
        "patterns": ["bye", "goodbye", "see you", "see ya", "farewell"],
        "responses": [
            "Goodbye! Have a wonderful day on campus! 🎓",
            "See you later! Come back if you have more questions!",
            "Bye! Don't forget I'm here for all your campus info needs!",
            "Take care! Hope to chat with you again soon! 😊"
        ]
    },
    "compliments": {
        "patterns": ["you are smart", "you are helpful", "you are amazing", "good job", "well done"],
        "responses": [
            "Thank you! I'm here to make your campus experience better!",
            "You're too kind! I'm just doing my best to help students!",
            "Thanks! I appreciate that! What else can I help with?",
            "That means a lot! I'm always learning to be more helpful! 😊"
        ]
    }
}

# ---------- SentenceTransformer ----------
print("Loading SentenceTransformer model...")
model = SentenceTransformer('paraphrase-MiniLM-L6-v2')
print("Model ready.")

keyword_embeddings = {}
for qa in campus_qa:
    for kw in qa["keywords"]:
        try:
            keyword_embeddings[kw.lower()] = model.encode(kw.lower(), convert_to_tensor=True)
        except Exception:
            continue

# ---------- Helpers ----------
def pick_non_repeating_response(session, category, responses):
    used = session.get("used_responses", {}).get(category, [])
    available = [r for r in responses if r not in used]
    if not available:
        available = responses
        used = []
    reply = random.choice(available)
    session.setdefault("used_responses", {})[category] = used + [reply]
    return reply

def handle_small_talk(user_message: str, session: Dict):
    user_lower = user_message.lower()
    for category, data in small_talk_responses.items():
        for pattern in data["patterns"]:
            if pattern in user_lower:
                reply = pick_non_repeating_response(session, category, data["responses"])
                print(f"💬 SMALL TALK: {category} -> '{reply}'")
                return reply, category, 0.9
    return None, None, 0.0

def get_best_match(user_message: str, session: Dict):
    user_lower = user_message.lower()
    for qa in campus_qa:
        canonical_kw = qa["keywords"][0].lower()
        for kw in qa["keywords"]:
            if kw.lower() in user_lower:
                reply = pick_non_repeating_response(session, canonical_kw, qa["answers"])
                print(f"✅ EXACT MATCH: '{kw}' -> '{reply}'")
                return reply, 0.95
    try:
        user_emb = model.encode(user_lower, convert_to_tensor=True)
        best_score = 0.0
        best_answer = None
        for qa in campus_qa:
            canonical_kw = qa["keywords"][0].lower()
            for kw in qa["keywords"]:
                emb = keyword_embeddings.get(kw.lower())
                if emb:
                    score = util.pytorch_cos_sim(user_emb, emb).item()
                    if score > best_score:
                        best_score = score
                        best_answer = pick_non_repeating_response(session, canonical_kw, qa["answers"])
        if best_score > 0.5:
            print(f"🔍 SEMANTIC MATCH: '{user_message}' -> score: {best_score:.2f} -> '{best_answer}'")
            return best_answer, best_score
        return None, best_score
    except Exception as e:
        print(f"Semantic matching error: {e}")
        return None, 0.0

async def mistral_smart_chat(user_message: str, conversation_history: List[Dict]):
    if not OLLAMA_AVAILABLE:
        return "I'm not sure about that. Try asking about campus facilities, schedules, or history!"
    try:
        system_prompt = """You are YXA, a friendly and concise campus assistant for Philippine Women's College.
CORE RULES:
- Keep responses SHORT (1-2 sentences max)
- Be FRIENDLY but PROFESSIONAL
- For campus questions: give direct, factual answers
- For small talk: be warm but brief
- If unsure: guide to campus topics

**SPECIFIC CAMPUS KNOWLEDGE - SENIOR HIGH SCHOOL STRANDS:**
ACADEMIC TRACK:
- **STEM** (Science, Technology, Engineering, and Mathematics)
- **ABM** (Accountancy, Business, and Management) 
- **HUMSS** (Humanities and Social Sciences)
- **TVL** (Technical-Vocational-Livelihood)
TECHNICAL-VOCATIONAL-LIVELIHOOD (TVL) TRACK:
- **ICT** (Information and Communications Technology)
- **Art & Design**
- **Home Economics** 
- **Tourism Management**

CAMPUS KNOWLEDGE:
- Classes START: 8:00 AM weekdays
- Classes END: 5:00 PM weekdays
- Library: 8AM-8PM weekdays, 9AM-5PM weekends
- Cafeteria: 7:30AM-6:00PM, Lunch: 11AM-1:30PM
- Flag ceremony: 7:30 AM
- Founded: 1919 by Conrado & Francisca Benitez
- Mission: Supportive, inclusive learning environment
- Campus locations: library, cafeteria, classrooms, admin offices
- PWC has campuses in Manila (main) AND Davao (Juna Subdivision, Matina, Davao City)
RESPONSE STYLE: Friendly, concise, helpful. Never long-winded."""

        messages = [{"role": "system", "content": system_prompt}] + conversation_history[-6:] + [{"role": "user", "content": user_message}]
        response = await asyncio.to_thread(ollama.chat, model="mistral", messages=messages)
        if hasattr(response, 'message') and hasattr(response.message, 'content'):
            bot_reply = response.message.content
        elif isinstance(response, dict) and 'message' in response:
            bot_reply = response['message'].get('content', '')
        else:
            bot_reply = str(response)
        bot_reply = bot_reply.strip()
        sentences = bot_reply.split('. ')
        if len(sentences) > 2:
            bot_reply = '. '.join(sentences[:2]) + '.'
        if len(bot_reply) > 300:
            bot_reply = bot_reply[:300] + "..."
        if not bot_reply:
            bot_reply = "Could you rephrase that? I'm here to help with campus information!"
        return bot_reply
    except Exception as e:
        print(f"🤖 Mistral error: {e}")
        return "I'm having trouble right now. Try asking about class schedules, library hours, or cafeteria times!"

async def log_interaction(user_message, bot_reply, score, source="local", session_id="unknown"):
    entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "user_message": user_message,
        "bot_reply": bot_reply,
        "score": score,
        "source": source,
        "session_id": session_id
    }
    try:
        if MONGO_CONNECTED:
            await asyncio.to_thread(logs_collection.insert_one, entry)
        with open("chat_logs.json", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"📝 Logged interaction: {session_id}")
    except Exception as e:
        print(f"❌ Logging error: {e}")

# ==================== CHAT ENDPOINT WITH ALL FIXES ====================
@app.post("/chat")
@limiter.limit("10/minute")
async def chat(request: Request, payload: ChatRequest):
    try:
        client_ip = request.client.host if request.client else "unknown"
        session_id = payload.session_id or f"{client_ip}_{str(uuid.uuid4())[:8]}"
        
        # Get or create session with persistence
        session = await get_or_create_session(session_id)
        user_message = payload.message or ""
        
        if not user_message.strip():
            raise CustomHTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Message cannot be empty",
                error_code="ERR_EMPTY_MESSAGE"
            )

        # ✅ FIXED: Greeting once per session
        if not session["has_greeted"]:
            session["has_greeted"] = True
            session["message_count"] = 1
            bot_greeting = pick_non_repeating_response(session, "greetings", [
                "Hello! I'm YXA, your campus assistant! Ask me about classes, library, or cafeteria! 🎓",
                "Hi there! I'm here to help with campus life. What would you like to know? 😊",
                "Hey! Welcome! I can tell you about class schedules, library hours, campus history and more!"
            ])
            session["history"].append({"role": "assistant", "content": bot_greeting})
            await save_session_to_db(session_id, session)
            return {
                "answer": bot_greeting, 
                "session_id": session_id, 
                "confidence": 1.0, 
                "source": "local"
            }

        session["message_count"] += 1
        session_history = session.get("history", [])
        session_history.append({"role": "user", "content": user_message})

        # Small Talk
        small_talk_reply, category, confidence = handle_small_talk(user_message, session)
        if small_talk_reply:
            session_history.append({"role": "assistant", "content": small_talk_reply})
            session["history"] = session_history
            await save_session_to_db(session_id, session)
            await log_interaction(user_message, small_talk_reply, confidence, "small_talk", session_id)
            return {
                "answer": small_talk_reply, 
                "session_id": session_id, 
                "confidence": confidence, 
                "source": "small_talk"
            }

        # Campus Knowledge
        campus_reply, confidence = get_best_match(user_message, session)
        if campus_reply:
            session_history.append({"role": "assistant", "content": campus_reply})
            session["history"] = session_history
            await save_session_to_db(session_id, session)
            await log_interaction(user_message, campus_reply, confidence, "local", session_id)
            return {
                "answer": campus_reply, 
                "session_id": session_id, 
                "confidence": confidence, 
                "source": "local"
            }

        # Mistral fallback
        mistral_reply = await mistral_smart_chat(user_message, session_history)
        session_history.append({"role": "assistant", "content": mistral_reply})
        session["history"] = session_history
        await save_session_to_db(session_id, session)
        await log_interaction(user_message, mistral_reply, 0.7, "mistral", session_id)
        return {
            "answer": mistral_reply, 
            "session_id": session_id, 
            "confidence": 0.7, 
            "source": "mistral"
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Chat endpoint error: {e}")
        raise CustomHTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Chat service temporarily unavailable",
            error_code="ERR_CHAT_SERVICE"
        )

# ==================== COMPLETE FLAGGING SYSTEM ====================
@app.post("/admin/flag-message")
async def flag_message(flag_data: FlagMessageRequest, session_id: str):
    """Flag a message for moderation"""
    try:
        flagged_entry = {
            "message_id": flag_data.message_id,
            "session_id": session_id,
            "user_message": flag_data.user_message,
            "bot_reply": flag_data.bot_reply,
            "reason": flag_data.reason,
            "flagged_at": datetime.datetime.now().isoformat(),
            "status": "pending"
        }
        
        if MONGO_CONNECTED:
            result = await asyncio.to_thread(flags_collection.insert_one, flagged_entry)
            return {
                "status": "success", 
                "message": "Message flagged for review",
                "flag_id": str(result.inserted_id)
            }
        else:
            raise CustomHTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database unavailable",
                error_code="ERR_DB_UNAVAILABLE"
            )
            
    except Exception as e:
        raise CustomHTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to flag message",
            error_code="ERR_FLAG_FAILED"
        )

@app.get("/admin/flagged-messages")
async def get_flagged_messages(status_filter: str = "pending"):
    """Get flagged messages for moderation"""
    try:
        if MONGO_CONNECTED:
            flagged = await asyncio.to_thread(
                flags_collection.find({"status": status_filter}).sort("flagged_at", -1)
            )
            flagged_list = []
            for flag in flagged:
                flagged_list.append({
                    "id": str(flag.get("_id")),
                    "message_id": flag.get("message_id"),
                    "session_id": flag.get("session_id"),
                    "user_message": flag.get("user_message"),
                    "bot_reply": flag.get("bot_reply"),
                    "reason": flag.get("reason"),
                    "flagged_at": flag.get("flagged_at"),
                    "status": flag.get("status")
                })
            return flagged_list
        return []
    except Exception as e:
        raise CustomHTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve flagged messages",
            error_code="ERR_RETRIEVE_FLAGGED"
        )

@app.post("/admin/flagged-messages/{flag_id}/resolve")
async def resolve_flagged_message(flag_id: str, action: str = "approve"):
    """Resolve a flagged message (approve or dismiss)"""
    try:
        if not MONGO_CONNECTED:
            raise CustomHTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database unavailable",
                error_code="ERR_DB_UNAVAILABLE"
            )
        
        if action not in ["approve", "dismiss"]:
            raise CustomHTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Action must be 'approve' or 'dismiss'",
                error_code="ERR_INVALID_ACTION"
            )
        
        result = await asyncio.to_thread(
            flags_collection.update_one,
            {"_id": ObjectId(flag_id)},
            {"$set": {
                "status": "resolved", 
                "resolved_at": datetime.datetime.now().isoformat(), 
                "action": action
            }}
        )
        
        if result.modified_count > 0:
            return {"status": "success", "message": f"Flag {action}ed successfully"}
        else:
            return {"status": "not_found", "message": "Flag not found"}
            
    except Exception as e:
        print(f"❌ Resolve flag error: {e}")
        raise CustomHTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to resolve flag",
            error_code="ERR_RESOLVE_FLAG"
        )

# ==================== COMPLETE ADMIN ENDPOINTS ====================
# Admin credentials
ADMIN_CREDENTIALS = {
    "username": "admin", 
    "password": "admin123"
}

@app.post("/admin/login")
async def admin_login(login_data: AdminLoginRequest):
    try:
        if (login_data.username == ADMIN_CREDENTIALS["username"] and 
            login_data.password == ADMIN_CREDENTIALS["password"]):
            return {"status": "success", "message": "Login successful"}
        else:
            raise CustomHTTPException(
                status_code=status.HTTP_401_UNAVAUTHORIZED,
                detail="Invalid credentials",
                error_code="ERR_INVALID_CREDENTIALS"
            )
    except Exception as e:
        raise CustomHTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Login failed",
            error_code="ERR_LOGIN_FAILED"
        )

@app.post("/admin/logout")
async def admin_logout():
    return {"status": "success", "message": "Logout successful"}

@app.post("/admin/faqs")
async def add_faq(faq_data: FAQRequest):
    try:
        if MONGO_CONNECTED:
            result = await asyncio.to_thread(
                knowledge_collection.insert_one,
                {
                    "question": faq_data.question,
                    "answer": faq_data.answer,
                    "created_at": datetime.datetime.now().isoformat()
                }
            )
            return {"status": "success", "id": str(result.inserted_id)}
        else:
            raise CustomHTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database unavailable",
                error_code="ERR_DB_UNAVAILABLE"
            )
    except Exception as e:
        print(f"❌ Add FAQ error: {e}")
        raise CustomHTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to add FAQ",
            error_code="ERR_ADD_FAQ"
        )

@app.get("/admin/faqs")
async def get_faqs(limit: int = 100):
    """Get all FAQs from knowledge base"""
    try:
        if not MONGO_CONNECTED:
            return []
        
        faqs_cursor = await asyncio.to_thread(knowledge_collection.find, {})
        faqs = []
        for faq in faqs_cursor:
            faqs.append({
                "id": str(faq.get("_id")),
                "question": faq.get("question", ""),
                "answer": faq.get("answer", ""),
                "created_at": faq.get("created_at", "")
            })
        
        # Return most recent first
        faqs.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return faqs[:limit]
        
    except Exception as e:
        print(f"❌ Get FAQs error: {e}")
        raise CustomHTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve FAQs",
            error_code="ERR_GET_FAQS"
        )

@app.delete("/admin/faqs/{faq_id}")
async def delete_faq(faq_id: str):
    """Delete a FAQ from knowledge base"""
    try:
        if not MONGO_CONNECTED:
            raise CustomHTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database unavailable",
                error_code="ERR_DB_UNAVAILABLE"
            )
        
        result = await asyncio.to_thread(
            knowledge_collection.delete_one,
            {"_id": ObjectId(faq_id)}
        )
        
        if result.deleted_count > 0:
            return {"status": "success", "message": "FAQ deleted successfully"}
        else:
            return {"status": "not_found", "message": "FAQ not found"}
            
    except Exception as e:
        print(f"❌ Delete FAQ error: {e}")
        raise CustomHTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete FAQ",
            error_code="ERR_DELETE_FAQ"
        )

@app.get("/admin/chat-logs")
async def get_chat_logs(limit: int = 50):
    """Get chat logs for admin review"""
    try:
        if not MONGO_CONNECTED:
            return {"status": "error", "message": "Database unavailable", "logs": []}
        
        logs_cursor = await asyncio.to_thread(
            logs_collection.find().sort("timestamp", -1).limit(limit)
        )
        logs = []
        for log in logs_cursor:
            logs.append({
                "id": str(log.get("_id")),
                "timestamp": log.get("timestamp", ""),
                "user_message": log.get("user_message", ""),
                "bot_reply": log.get("bot_reply", ""),
                "score": log.get("score", 0),
                "source": log.get("source", ""),
                "session_id": log.get("session_id", "")
            })
        
        return {"status": "success", "logs": logs}
        
    except Exception as e:
        print(f"❌ Get chat logs error: {e}")
        raise CustomHTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve chat logs",
            error_code="ERR_GET_CHAT_LOGS"
        )

@app.get("/admin/analytics")
async def get_analytics():
    """Get system analytics and usage statistics"""
    try:
        analytics = {
            "mongodb_connected": MONGO_CONNECTED,
            "ollama_available": OLLAMA_AVAILABLE,
            "active_sessions_in_memory": len(user_sessions),
            "knowledge_base_size": len(campus_qa)
        }
        
        if MONGO_CONNECTED:
            # Get counts from MongoDB
            total_logs = await asyncio.to_thread(logs_collection.count_documents, {})
            total_sessions = await asyncio.to_thread(sessions_collection.count_documents, {})
            total_faqs = await asyncio.to_thread(knowledge_collection.count_documents, {})
            total_flags_pending = await asyncio.to_thread(flags_collection.count_documents, {"status": "pending"})
            
            analytics.update({
                "total_logs": total_logs,
                "total_sessions": total_sessions,
                "total_faqs": total_faqs,
                "flags_pending": total_flags_pending
            })
            
            # Get today's messages
            today = datetime.datetime.now().date()
            start_of_day = datetime.datetime.combine(today, datetime.time.min)
            messages_today = await asyncio.to_thread(
                logs_collection.count_documents,
                {"timestamp": {"$gte": start_of_day.isoformat()}}
            )
            analytics["messages_today"] = messages_today
            
            # Get top questions
            pipeline = [
                {"$match": {"source": {"$in": ["local", "small_talk"]}}},
                {"$group": {"_id": "$user_message", "count": {"$sum": 1}}},
                {"$sort": {"count": -1}},
                {"$limit": 5}
            ]
            top_questions_data = await asyncio.to_thread(logs_collection.aggregate, pipeline)
            top_questions = [item["_id"] for item in top_questions_data]
            analytics["top_questions"] = top_questions
        
        return analytics
        
    except Exception as e:
        print(f"❌ Analytics error: {e}")
        raise CustomHTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to compute analytics",
            error_code="ERR_ANALYTICS"
        )

@app.get("/admin/health")
async def get_system_health():
    """Get system health status"""
    try:
        health = {
            "timestamp": datetime.datetime.now().isoformat(),
            "api_status": "healthy",
            "mongodb": {
                "connected": MONGO_CONNECTED,
                "status": "connected" if MONGO_CONNECTED else "disconnected"
            },
            "ollama": {
                "available": OLLAMA_AVAILABLE,
                "status": "available" if OLLAMA_AVAILABLE else "unavailable"
            },
            "sentence_transformer": {
                "loaded": True,
                "status": "loaded"
            }
        }
        
        # Test MongoDB connection
        if MONGO_CONNECTED:
            try:
                await asyncio.to_thread(client.admin.command, 'ping')
                health["mongodb"]["ping"] = True
            except Exception as e:
                health["mongodb"]["ping"] = False
                health["mongodb"]["error"] = str(e)
                health["api_status"] = "degraded"
        
        return health
        
    except Exception as e:
        print(f"❌ Health check error: {e}")
        raise CustomHTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Health check failed",
            error_code="ERR_HEALTH_CHECK"
        )

# ==================== STATUS, HOME, DEBUG ====================
@app.get("/status")
def status():
    return {
        "status": "✅ Running",
        "mongodb": "🟢 Connected" if MONGO_CONNECTED else "🔴 Not connected",
        "ollama": "🧠 Available" if OLLAMA_AVAILABLE else "❌ Not available",
        "knowledge_items": len(campus_qa),
        "active_sessions": len(user_sessions),
        "timestamp": datetime.datetime.now().isoformat()
    }

@app.get("/")
def home():
    return {"message": "🤖 YXA Smart Campus Assistant is running! No more loops! 🎯"}

@app.get("/debug-sessions")
async def debug_sessions():
    return {
        session_id: {
            "message_count": session_data["message_count"],
            "has_greeted": session_data["has_greeted"],
            "history_length": len(session_data.get("history", []))
        } for session_id, session_data in user_sessions.items()
    }

