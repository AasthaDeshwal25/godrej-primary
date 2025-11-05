import os
import json
import hashlib
import traceback
import logging
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename
import numpy as np
from typing import TypedDict, List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredPowerPointLoader,
    Docx2txtLoader,
)
from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi
from dotenv import load_dotenv
from bson import json_util
import tempfile
import io

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Configuration
app.config['MAX_CONTENT_LENGTH'] = int(os.getenv('MAX_FILE_SIZE', 16 * 1024 * 1024))  # 16MB default
ALLOWED_EXTENSIONS = {'pdf', 'pptx', 'ppt', 'docx'}
TOP_K_LIMIT = int(os.getenv('TOP_K_LIMIT', 100))
BATCH_SIZE_LIMIT = int(os.getenv('BATCH_SIZE_LIMIT', 20))
EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2')
LLM_MODEL = os.getenv('LLM_MODEL', 'gemini-2.0-flash')

# MongoDB setup with better connection handling
try:
    uri = os.getenv("MONGODB_URI")
    if not uri:
        raise ValueError("MONGODB_URI not found in environment variables")
    
    client = MongoClient(
        uri, 
        server_api=ServerApi('1'),
        serverSelectionTimeoutMS=5000,
        connectTimeoutMS=10000
    )
    # Test connection
    client.admin.command('ping')
    logger.info("MongoDB connection successful")
    
    db = client['vendor_matching_db']
    vendors_collection = db['vendors']
    ps_collection = db['problem_statements']
    vendor_capabilities_collection = db['vendor_capabilities']
    ps_analysis_collection = db['ps_analysis']
    vendor_embeddings_collection = db['vendor_embeddings']
    ps_embeddings_collection = db['ps_embeddings']
except Exception as e:
    logger.error(f"MongoDB connection failed: {str(e)}")
    raise

# Initialize models
try:
    model = SentenceTransformer(EMBEDDING_MODEL)
    logger.info(f"Loaded embedding model: {EMBEDDING_MODEL}")
except Exception as e:
    logger.error(f"Failed to load embedding model: {str(e)}")
    raise

try:
    os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
    if not os.environ.get("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not found in environment variables")
    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)
    logger.info(f"Initialized LLM: {LLM_MODEL}")
except Exception as e:
    logger.error(f"Failed to initialize LLM: {str(e)}")
    raise


# Graph State
class GraphState(TypedDict):
    problem_statement: str
    vendors: List[Dict[str, str]]
    ps_analysis: Dict[str, Any]
    ps_embedding: np.ndarray
    vendor_capabilities: List[Dict[str, Any]]
    vendor_embeddings: List[np.ndarray]


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def serialize_mongo_doc(doc):
    """Convert MongoDB document to JSON serializable format"""
    return json.loads(json_util.dumps(doc)) if doc else None


def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def validate_file(file) -> bool:
    """Validate uploaded file"""
    if not file or not file.filename:
        raise ValueError("No file provided")
    if not allowed_file(file.filename):
        raise ValueError(f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}")
    
    # Check file size
    file.seek(0, 2)
    size = file.tell()
    file.seek(0)
    
    if size == 0:
        raise ValueError("File is empty")
    if size > app.config['MAX_CONTENT_LENGTH']:
        raise ValueError(f"File too large. Maximum size: {app.config['MAX_CONTENT_LENGTH'] / (1024*1024):.1f}MB")
    
    return True


def load_document(file_bytes: bytes, file_extension: str) -> str:
    """Load document from bytes and extract text"""
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_extension}") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        if file_extension.lower() == "pdf":
            loader = PyPDFLoader(tmp_path)
        elif file_extension.lower() in ["pptx", "ppt"]:
            loader = UnstructuredPowerPointLoader(tmp_path)
        elif file_extension.lower() == "docx":
            loader = Docx2txtLoader(tmp_path)
        else:
            raise ValueError("Unsupported file type")
        
        docs = loader.load()
        text = "\n".join([doc.page_content for doc in docs])
        
        if not text or len(text.strip()) < 50:
            raise ValueError("Document content is too short or empty")
        
        return text
    finally:
        try:
            os.remove(tmp_path)
        except Exception as e:
            logger.warning(f"Failed to delete temporary file {tmp_path}: {str(e)}")


def get_content_hash(content: str) -> str:
    """Generate SHA-256 hash of content"""
    return hashlib.sha256(content.encode()).hexdigest()


def load_cached_analysis(collection, content_hash: str) -> Dict[str, Any]:
    """Load cached analysis from MongoDB"""
    try:
        doc = collection.find_one({"content_hash": content_hash})
        return doc.get("data") if doc else None
    except Exception as e:
        logger.error(f"Error loading cached analysis: {str(e)}")
        return None


def save_analysis(collection, content_hash: str, data: Dict[str, Any]):
    """Save analysis to MongoDB cache"""
    try:
        collection.update_one(
            {"content_hash": content_hash},
            {"$set": {"content_hash": content_hash, "data": data}},
            upsert=True
        )
    except Exception as e:
        logger.error(f"Error saving analysis: {str(e)}")


def load_embedding(collection, content_hash: str) -> np.ndarray:
    """Load cached embedding from MongoDB"""
    try:
        doc = collection.find_one({"content_hash": content_hash})
        if doc and "embedding" in doc:
            return np.array(doc["embedding"])
        return None
    except Exception as e:
        logger.error(f"Error loading cached embedding: {str(e)}")
        return None


def save_embedding(collection, content_hash: str, embedding: np.ndarray):
    """Save embedding to MongoDB cache"""
    try:
        collection.update_one(
            {"content_hash": content_hash},
            {"$set": {"content_hash": content_hash, "embedding": embedding.tolist()}},
            upsert=True
        )
    except Exception as e:
        logger.error(f"Error saving embedding: {str(e)}")


def create_text_representation(data: Dict[str, Any]) -> str:
    """Create text representation from structured data for embedding"""
    text_parts = []
    for key, value in data.items():
        if key != "name":
            if isinstance(value, (dict, list)):
                text_parts.append(f"{key}: {json.dumps(value)}")
            else:
                text_parts.append(f"{key}: {value}")
    return " ".join(text_parts)


# ============================================================================
# CORE PROCESSING FUNCTIONS
# ============================================================================

def process_vendor_profile(vendor_name: str, vendor_text: str) -> Tuple[Dict[str, Any], np.ndarray]:
    """Extract vendor capabilities and generate embedding"""
    vendor_hash = get_content_hash(f"{vendor_name}:{vendor_text}")

    # Check MongoDB for capabilities
    capabilities = load_cached_analysis(vendor_capabilities_collection, vendor_hash)
    if not capabilities:
        logger.info(f"Analyzing vendor capabilities for: {vendor_name}")
        prompt = PromptTemplate.from_template("""
        From this vendor profile, extract:
        1. Key technical domains (e.g., NLP, CV, ML)
        2. Tools and frameworks used
        3. Core capabilities (e.g., scalability, real-time processing)
        4. Industry experience
        5. Team size and project scale

        Vendor Profile: {vendor_text}

        Provide structured output in JSON format.
        """)
        chain = prompt | llm | JsonOutputParser()
        capabilities = chain.invoke({"vendor_text": vendor_text})
        capabilities["name"] = vendor_name
        save_analysis(vendor_capabilities_collection, vendor_hash, capabilities)
    else:
        logger.info(f"Using cached capabilities for: {vendor_name}")

    # Check MongoDB for embedding
    embedding = load_embedding(vendor_embeddings_collection, vendor_hash)
    if embedding is None:
        logger.info(f"Generating embedding for: {vendor_name}")
        text_representation = create_text_representation(capabilities)
        embedding = model.encode([text_representation])[0]
        save_embedding(vendor_embeddings_collection, vendor_hash, embedding)
    else:
        logger.info(f"Using cached embedding for: {vendor_name}")

    return capabilities, embedding


def process_problem_statement(problem_statement: str) -> Tuple[Dict[str, Any], np.ndarray]:
    """Analyze problem statement and generate embedding"""
    ps_hash = get_content_hash(problem_statement)

    # Check MongoDB for analysis
    analysis = load_cached_analysis(ps_analysis_collection, ps_hash)
    if not analysis:
        logger.info("Analyzing problem statement")
        prompt = PromptTemplate.from_template("""
        Analyze this problem statement and extract:
        1. Primary technical domains (e.g., NLP, CV, ML)
        2. Required tools or frameworks
        3. Key technical requirements (e.g., real-time, accuracy)
        4. Deployment constraints (e.g., cloud, edge)
        5. Project complexity (e.g., research, production)

        Problem Statement: {problem_statement}

        Provide structured analysis in JSON format.
        """)
        chain = prompt | llm | JsonOutputParser()
        analysis = chain.invoke({"problem_statement": problem_statement})
        save_analysis(ps_analysis_collection, ps_hash, analysis)
    else:
        logger.info("Using cached problem statement analysis")

    # Check MongoDB for embedding
    embedding = load_embedding(ps_embeddings_collection, ps_hash)
    if embedding is None:
        logger.info("Generating problem statement embedding")
        text_representation = create_text_representation(analysis)
        embedding = model.encode([text_representation])[0]
        save_embedding(ps_embeddings_collection, ps_hash, embedding)
    else:
        logger.info("Using cached problem statement embedding")

    return analysis, embedding


def shortlist_vendors(
    ps_embedding: np.ndarray, 
    vendor_embeddings: List[np.ndarray], 
    vendor_capabilities: List[Dict[str, Any]], 
    top_k: int = 20
) -> List[Dict[str, Any]]:
    """Calculate semantic similarity and shortlist top vendors"""
    similarities = cosine_similarity([ps_embedding], np.array(vendor_embeddings))[0]
    similarity_results = [
        {
            "name": cap["name"],
            "semantic_similarity_score": float(similarities[i]),
            "similarity_percentage": float(similarities[i]) * 100,
            "vendor_capabilities": cap
        }
        for i, cap in enumerate(vendor_capabilities)
    ]
    similarity_results.sort(key=lambda x: x["semantic_similarity_score"], reverse=True)
    return similarity_results[:top_k]


# Configuration for scoring weights
SCORING_WEIGHTS = {
    "domain_fit": 0.4,
    "tools_fit": 0.3,
    "experience": 0.2,
    "scalability": 0.1
}

def calculate_composite_score(scores: Dict[str, float]) -> float:
    """Calculate weighted composite score from individual criteria scores"""
    composite = (
        scores.get("domain_fit", 0) * SCORING_WEIGHTS["domain_fit"] +
        scores.get("tools_fit", 0) * SCORING_WEIGHTS["tools_fit"] +
        scores.get("experience", 0) * SCORING_WEIGHTS["experience"] +
        scores.get("scalability", 0) * SCORING_WEIGHTS["scalability"]
    )
    return round(composite, 2)

def evaluate_shortlist(
    ps_analysis: Dict[str, Any], 
    shortlist: List[Dict[str, Any]], 
    batch_size: int = 5
) -> List[Dict[str, Any]]:
    """Evaluate shortlisted vendors using multi-criteria LLM evaluation in batches"""
    
    prompt = PromptTemplate.from_template("""
    Evaluate the following vendors against the problem statement requirements using multiple criteria:
    
    Problem Requirements: {ps_analysis}
    Vendors: {vendor_batch}

    For each vendor, provide scores (0-100) for the following criteria:
    1. Domain Fit: How well does vendor expertise align with the problem's domain?
    2. Technical Tools/Stack Fit: Do they have the right tools and technology stack?
    3. Experience/Track Record: Have they solved similar problems before?
    4. Scalability & Delivery Capacity: Can they handle the project size and timelines?
    
    Additionally provide:
    - Overall justification explaining the scores
    - Key strengths of the vendor
    - Potential concerns or gaps

    Return structured JSON output:
    [
        {{
            "name": str,
            "domain_fit": float (0-100),
            "tools_fit": float (0-100),
            "experience": float (0-100),
            "scalability": float (0-100),
            "justification": str,
            "strengths": [str],
            "concerns": [str]
        }}
    ]
    """)
    
    chain = prompt | llm | JsonOutputParser()

    results = []
    for i in range(0, len(shortlist), batch_size):
        batch = shortlist[i:i + batch_size]
        batch_capabilities = [v["vendor_capabilities"] for v in batch]
        
        try:
            logger.info(f"Evaluating batch {i//batch_size + 1}/{(len(shortlist)-1)//batch_size + 1}")
            batch_results = chain.invoke({
                "ps_analysis": json.dumps(ps_analysis),
                "vendor_batch": json.dumps(batch_capabilities)
            })
            
            for j, result in enumerate(batch_results):
                # Extract individual scores
                scores = {
                    "domain_fit": result.get("domain_fit", 0),
                    "tools_fit": result.get("tools_fit", 0),
                    "experience": result.get("experience", 0),
                    "scalability": result.get("scalability", 0)
                }
                
                # Calculate composite score
                composite_score = calculate_composite_score(scores)
                
                # Build result object
                results.append({
                    **batch[j],
                    "domain_fit_score": scores["domain_fit"],
                    "tools_fit_score": scores["tools_fit"],
                    "experience_score": scores["experience"],
                    "scalability_score": scores["scalability"],
                    "composite_score": composite_score,
                    "justification": result.get("justification", ""),
                    "strengths": result.get("strengths", []),
                    "concerns": result.get("concerns", [])
                })
                
        except Exception as e:
            logger.error(f"LLM evaluation error for batch: {str(e)}")
            # Fallback to semantic similarity with default scores
            for vendor in batch:
                semantic_score = vendor.get("semantic_similarity_score", 0) * 100
                results.append({
                    **vendor,
                    "domain_fit_score": semantic_score,
                    "tools_fit_score": semantic_score * 0.8,
                    "experience_score": semantic_score * 0.7,
                    "scalability_score": semantic_score * 0.6,
                    "composite_score": semantic_score * 0.8,
                    "justification": "Fallback to semantic similarity due to evaluation error",
                    "strengths": ["Automated evaluation based on semantic similarity"],
                    "concerns": ["Manual review recommended - automated evaluation used"]
                })
    
    # Sort by composite score
    results.sort(key=lambda x: x["composite_score"], reverse=True)
    return results

def validate_matching_params(top_k: int, batch_size: int):
    """Validate matching parameters"""
    if not isinstance(top_k, int) or top_k < 1 or top_k > TOP_K_LIMIT:
        raise ValueError(f"top_k must be between 1 and {TOP_K_LIMIT}")
    if not isinstance(batch_size, int) or batch_size < 1 or batch_size > BATCH_SIZE_LIMIT:
        raise ValueError(f"batch_size must be between 1 and {BATCH_SIZE_LIMIT}")


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.before_request
def log_request():
    """Log all incoming requests"""
    logger.info(f"{request.method} {request.path} from {request.remote_addr}")


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    try:
        client.admin.command('ping')
        return jsonify({
            "status": "healthy", 
            "database": "connected",
            "embedding_model": EMBEDDING_MODEL,
            "llm_model": LLM_MODEL
        }), 200
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return jsonify({"status": "unhealthy", "database": "disconnected"}), 503


@app.route('/api/dashboard', methods=['GET'])
def get_dashboard():
    """Get dashboard statistics"""
    try:
        vendors = list(vendors_collection.find())
        ps_list = list(ps_collection.find())
        cached_analyses = (
            vendor_capabilities_collection.count_documents({}) + 
            ps_analysis_collection.count_documents({})
        )
        
        recent_vendors = [v['name'] for v in vendors[-3:]] if vendors else []
        recent_ps = [ps['title'] for ps in ps_list[-3:]] if ps_list else []
        
        data = {
            "total_vendors": len(vendors),
            "total_ps": len(ps_list),
            "cached_analyses": cached_analyses,
            "recent_vendors": recent_vendors,
            "recent_ps": recent_ps
        }
        return jsonify(data), 200
    except Exception as e:
        logger.error(f"Dashboard error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": "Failed to fetch dashboard data"}), 500


@app.route('/api/vendor_submission', methods=['POST'])
def vendor_submission():
    """Submit and process vendor profile"""
    try:
        if 'file' not in request.files or not request.form.get('vendor_name'):
            return jsonify({"error": "Vendor name and file are required"}), 400
        
        vendor_name = request.form.get('vendor_name').strip()
        if not vendor_name or len(vendor_name) > 100:
            return jsonify({"error": "Invalid vendor name (max 100 characters)"}), 400
            
        file = request.files['file']
        validate_file(file)
        
        # Read file bytes directly (in memory)
        file_bytes = file.read()
        file_ext = secure_filename(file.filename).rsplit('.', 1)[1]

        # Process document in memory
        text = load_document(file_bytes, file_ext)
        vendor_data = {"name": vendor_name, "text": text}
        
        # Store in MongoDB
        vendors_collection.update_one(
            {"name": vendor_name},
            {"$set": vendor_data},
            upsert=True
        )
        
        # Process vendor profile and cache
        capabilities, embedding = process_vendor_profile(vendor_name, text)
        
        logger.info(f"Vendor '{vendor_name}' onboarded successfully")
        return jsonify({"message": f"Vendor '{vendor_name}' onboarded and cached!"}), 200
    except ValueError as ve:
        logger.warning(f"Validation error: {str(ve)}")
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        logger.error(f"Vendor submission error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": "Failed to process vendor submission"}), 500


@app.route('/api/ps_submission', methods=['POST'])
def ps_submission():
    """Submit and process problem statement"""
    try:
        data = request.json
        title = data.get('title', '').strip()
        description = data.get('description', '').strip()
        outcomes = data.get('outcomes', '').strip()
        
        if not title or not description or not outcomes:
            return jsonify({"error": "Title, description, and outcomes are required"}), 400
        
        if len(title) > 200:
            return jsonify({"error": "Title too long (max 200 characters)"}), 400
        
        ps_id = hashlib.md5(title.encode()).hexdigest()[:8]
        problem_statement = f"Title: {title}\nDescription: {description}\nOutcomes: {outcomes}"
        ps_data = {
            "id": ps_id,
            "title": title,
            "description": description,
            "outcomes": outcomes,
            "full_statement": problem_statement
        }
        
        # Store in MongoDB
        ps_collection.update_one(
            {"id": ps_id},
            {"$set": ps_data},
            upsert=True
        )
        
        # Process and cache
        analysis, embedding = process_problem_statement(problem_statement)
        
        logger.info(f"Problem statement '{title}' (ID: {ps_id}) processed successfully")
        return jsonify({"message": f"PS '{title}' (ID: {ps_id}) processed and cached!"}), 200
    except ValueError as ve:
        logger.warning(f"Validation error: {str(ve)}")
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        logger.error(f"PS submission error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": "Failed to process problem statement"}), 500

@app.route('/api/vendor_matching', methods=['POST'])
def vendor_matching():
    """Match vendors to problem statement with multi-criteria evaluation"""
    try:
        data = request.json
        ps_id = data.get('ps_id')
        top_k = int(data.get('top_k', 20))
        batch_size = int(data.get('batch_size', 5))
        
        # Validate inputs
        validate_matching_params(top_k, batch_size)
        
        logger.info(f"Starting matching for PS ID: {ps_id}, top_k: {top_k}, batch_size: {batch_size}")
        
        # Fetch selected problem statement
        selected_ps = ps_collection.find_one({"id": ps_id})
        if not selected_ps:
            return jsonify({"error": "Problem statement not found"}), 404
        
        problem_statement = selected_ps["full_statement"]
        vendors = list(vendors_collection.find())
        if not vendors:
            return jsonify({"error": "No vendors available"}), 400
        
        # Get PS hash and load cached data (will generate if not exists)
        ps_hash = get_content_hash(problem_statement)
        ps_analysis, ps_embedding = process_problem_statement(problem_statement)
        
        # Process vendors - use cached data where available
        vendor_capabilities = []
        vendor_embeddings = []
        vendors_processed = 0
        vendors_from_cache = 0
        
        for vendor in vendors:
            vendor_hash = get_content_hash(f"{vendor['name']}:{vendor['text']}")
            
            # Try to load from cache first
            cap = load_cached_analysis(vendor_capabilities_collection, vendor_hash)
            emb = load_embedding(vendor_embeddings_collection, vendor_hash)
            
            # If not in cache, process and cache
            if cap is None or emb is None:
                logger.info(f"Processing vendor (not in cache): {vendor['name']}")
                cap, emb = process_vendor_profile(vendor["name"], vendor["text"])
                vendors_processed += 1
            else:
                logger.info(f"Using cached data for vendor: {vendor['name']}")
                vendors_from_cache += 1
            
            vendor_capabilities.append(cap)
            vendor_embeddings.append(emb)
        
        logger.info(f"Vendors from cache: {vendors_from_cache}, Newly processed: {vendors_processed}")
        
        # Shortlist vendors
        shortlist = shortlist_vendors(ps_embedding, vendor_embeddings, vendor_capabilities, top_k=top_k)
        logger.info(f"Shortlisted {len(shortlist)} vendors")
        
        # Evaluate shortlist with multi-criteria
        final_results = evaluate_shortlist(ps_analysis, shortlist, batch_size=batch_size)
        logger.info(f"Evaluation complete: {len(final_results)} results")
        
        # Convert selected_ps to JSON-serializable format
        selected_ps_serializable = json.loads(json_util.dumps(selected_ps))
        
        # Prepare response
        response = {
            "problem_statement": selected_ps_serializable,
            "results": final_results,
            "total_vendors_analyzed": len(vendors),
            "shortlisted_vendors": len(final_results),
            "top_composite_score": final_results[0]["composite_score"] if final_results else 0,
            "cache_stats": {
                "vendors_from_cache": vendors_from_cache,
                "vendors_processed": vendors_processed
            }
        }
        
        return jsonify(response), 200
        
    except ValueError as ve:
        logger.warning(f"Validation error: {str(ve)}")
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        logger.error(f"Matching error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": "An internal error occurred during matching"}), 500

@app.route('/api/download_results/<ps_id>', methods=['GET'])
def download_results(ps_id):
    """Download matching results as JSON"""
    try:
        selected_ps = ps_collection.find_one({"id": ps_id})
        if not selected_ps:
            return jsonify({"error": "Problem statement not found"}), 404
        
        problem_statement = selected_ps["full_statement"]
        vendors = list(vendors_collection.find())
        if not vendors:
            return jsonify({"error": "No vendors available"}), 400
        
        # Process and match
        ps_analysis, ps_embedding = process_problem_statement(problem_statement)
        vendor_capabilities = []
        vendor_embeddings = []
        for vendor in vendors:
            cap, emb = process_vendor_profile(vendor["name"], vendor["text"])
            vendor_capabilities.append(cap)
            vendor_embeddings.append(emb)
        
        shortlist = shortlist_vendors(ps_embedding, vendor_embeddings, vendor_capabilities)
        final_results = evaluate_shortlist(ps_analysis, shortlist)
        
        # Convert to JSON-serializable format
        selected_ps_serializable = json.loads(json_util.dumps(selected_ps))
        results = {
            "problem_statement": selected_ps_serializable,
            "results": final_results,
            "generated_at": json_util.default({"$date": {"$numberLong": str(int(os.times().elapsed * 1000))}})
        }
        results_json = json.dumps(results, indent=2, default=json_util.default)
        
        logger.info(f"Downloaded results for PS: {ps_id}")
        return send_file(
            io.BytesIO(results_json.encode()),
            mimetype='application/json',
            as_attachment=True,
            download_name=f"matching_results_{ps_id}.json"
        )
    except Exception as e:
        logger.error(f"Download error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": "Failed to generate download"}), 500


@app.route('/api/problem_statements', methods=['GET'])
def get_problem_statements():
    """Get all problem statements"""
    try:
        ps_list = list(ps_collection.find())
        ps_options = [
            json.loads(json_util.dumps({"id": ps["id"], "title": ps["title"]})) 
            for ps in ps_list
        ]
        return jsonify(ps_options), 200
    except Exception as e:
        logger.error(f"Error fetching problem statements: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": "Failed to fetch problem statements"}), 500


@app.route('/api/clear_cache', methods=['POST'])
def clear_cache():
    """Clear all cached data"""
    try:
        vendor_capabilities_collection.delete_many({})
        ps_analysis_collection.delete_many({})
        vendor_embeddings_collection.delete_many({})
        ps_embeddings_collection.delete_many({})
        logger.info("Cache cleared successfully")
        return jsonify({"message": "Cache cleared successfully!"}), 200
    except Exception as e:
        logger.error(f"Cache clear error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": "Failed to clear cache"}), 500


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error"""
    return jsonify({"error": f"File too large. Maximum size: {app.config['MAX_CONTENT_LENGTH'] / (1024*1024):.1f}MB"}), 413


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({"error": "Endpoint not found"}), 404


@app.route('/api/vendors', methods=['GET'])
def get_all_vendors():
    """Get all vendors with their information"""
    try:
        vendors = list(vendors_collection.find())
        
        # Enrich vendor data with capabilities if available
        enriched_vendors = []
        for vendor in vendors:
            vendor_hash = get_content_hash(f"{vendor['name']}:{vendor['text']}")
            capabilities = load_cached_analysis(vendor_capabilities_collection, vendor_hash)
            
            vendor_info = {
                "name": vendor["name"],
                "text_preview": vendor["text"][:500] + "..." if len(vendor["text"]) > 500 else vendor["text"],
                "full_text_length": len(vendor["text"]),
                "capabilities": capabilities if capabilities else None,
                "has_embedding": load_embedding(vendor_embeddings_collection, vendor_hash) is not None
            }
            enriched_vendors.append(vendor_info)
        
        # Sort by name
        enriched_vendors.sort(key=lambda x: x["name"].lower())
        
        logger.info(f"Fetched {len(enriched_vendors)} vendors")
        return jsonify({
            "total": len(enriched_vendors),
            "vendors": enriched_vendors
        }), 200
    except Exception as e:
        logger.error(f"Error fetching vendors: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": "Failed to fetch vendors"}), 500


@app.route('/api/vendors/<vendor_name>', methods=['GET'])
def get_vendor_details(vendor_name):
    """Get detailed information for a specific vendor"""
    try:
        vendor = vendors_collection.find_one({"name": vendor_name})
        if not vendor:
            return jsonify({"error": "Vendor not found"}), 404
        
        vendor_hash = get_content_hash(f"{vendor['name']}:{vendor['text']}")
        capabilities = load_cached_analysis(vendor_capabilities_collection, vendor_hash)
        embedding = load_embedding(vendor_embeddings_collection, vendor_hash)
        
        vendor_details = {
            "name": vendor["name"],
            "full_text": vendor["text"],
            "text_length": len(vendor["text"]),
            "capabilities": capabilities,
            "has_embedding": embedding is not None,
            "embedding_dimensions": len(embedding) if embedding is not None else 0
        }
        
        return jsonify(vendor_details), 200
    except Exception as e:
        logger.error(f"Error fetching vendor details: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": "Failed to fetch vendor details"}), 500


@app.route('/api/vendors/<vendor_name>', methods=['DELETE'])
def delete_vendor(vendor_name):
    """Delete a vendor and its cached data"""
    try:
        vendor = vendors_collection.find_one({"name": vendor_name})
        if not vendor:
            return jsonify({"error": "Vendor not found"}), 404
        
        # Delete vendor
        vendors_collection.delete_one({"name": vendor_name})
        
        # Delete cached data
        vendor_hash = get_content_hash(f"{vendor['name']}:{vendor['text']}")
        vendor_capabilities_collection.delete_one({"content_hash": vendor_hash})
        vendor_embeddings_collection.delete_one({"content_hash": vendor_hash})
        
        logger.info(f"Deleted vendor: {vendor_name}")
        return jsonify({"message": f"Vendor '{vendor_name}' deleted successfully"}), 200
    except Exception as e:
        logger.error(f"Error deleting vendor: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": "Failed to delete vendor"}), 500


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({"error": "Internal server error occurred"}), 500


if __name__ == '__main__':
    logger.info("Starting Flask application")
    app.run(debug=True, host='0.0.0.0', port=5000)