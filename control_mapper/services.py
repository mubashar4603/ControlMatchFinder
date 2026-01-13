"""
Production-Ready NLP-based control matching service using multi-dimensional weighted similarity

This system is designed for production use to:
1. Compare new controls against existing control inventory
2. Determine if a control already exists (duplicate) or is genuinely new
3. Find the best matching existing control with high confidence
4. Prevent duplicate controls from being added to the inventory

Key Features:
- Multi-dimensional weighted matching (System, Activity, Frequency, Trigger/Response, Evidence)
- Confidence thresholds for "existing vs new" classification
- Exact and near-exact duplicate detection
- Production-ready error handling and validation
- Optimized performance for large control inventories
- Detailed explanations for audit and regulatory compliance

This implementation uses a structured approach similar to ChatGPT's control matching:
- Extracts structured attributes (systems, frequency, activity types, etc.)
- Scores each dimension separately with weighted importance
- Provides detailed explanations for audit defensibility
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import logging
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict
from enum import Enum

# Try to import sentence transformers for advanced semantic similarity (like ChatGPT)
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    if logging.getLogger(__name__).isEnabledFor(logging.INFO):
        logging.getLogger(__name__).info(
            "sentence-transformers not available. Install with: pip install sentence-transformers. "
            "Falling back to TF-IDF for semantic similarity."
        )

# Configure logging for production
logger = logging.getLogger(__name__)

# Global singleton for semantic model (loads once at server startup)
_shared_semantic_model = None
_shared_semantic_model_available = False


def get_shared_semantic_model():
    """
    Get or create the shared semantic model instance.
    This ensures the model loads only once at server startup, not on every query.
    """
    global _shared_semantic_model, _shared_semantic_model_available
    
    if _shared_semantic_model is None and SENTENCE_TRANSFORMERS_AVAILABLE:
        try:
            print("🔄 Loading sentence transformer model ONCE at server startup (like ChatGPT uses)...")
            _shared_semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
            _shared_semantic_model_available = True
            print("✅ Sentence transformer model loaded successfully! (Shared across all matchers)")
            if logger.isEnabledFor(logging.INFO):
                logger.info("Shared semantic similarity model loaded (sentence-transformers)")
        except Exception as e:
            print(f"⚠️ Failed to load sentence transformer: {str(e)}")
            print("⚠️ Falling back to TF-IDF only (less accurate)")
            if logger.isEnabledFor(logging.WARNING):
                logger.warning(f"Failed to load shared semantic model: {str(e)}. Using TF-IDF only.")
            _shared_semantic_model_available = False
    elif not SENTENCE_TRANSFORMERS_AVAILABLE:
        if logger.isEnabledFor(logging.INFO):
            logger.info("sentence-transformers not available. Install with: pip install sentence-transformers torch")
        _shared_semantic_model_available = False
    
    return _shared_semantic_model, _shared_semantic_model_available


class ControlMatchStatus(Enum):
    """Enumeration for control match status classification"""
    EXACT_DUPLICATE = "exact_duplicate"  # 100% match - identical control exists
    NEAR_DUPLICATE = "near_duplicate"    # 90-99% match - very similar control exists
    EXISTING = "existing"                 # 75-89% match - similar control exists
    SIMILAR = "similar"                  # 60-74% match - somewhat similar control exists
    NEW = "new"                           # <60% match - likely a new control


class ControlMatcher:
    """
    Enhanced service for matching control descriptions using multi-dimensional NLP techniques.
    
    This matcher uses a weighted attribute-based approach that evaluates controls across
    five key dimensions, similar to how human auditors and risk professionals match controls:
    
    1. System/Application (25% weight) - Identifies the system or application mentioned
    2. Control Activity Type (25% weight) - Matches the type of control activity
    3. Frequency (20% weight) - Matches execution frequency (Daily, Weekly, etc.)
    4. Trigger & Response (20% weight) - Matches error detection and remediation patterns
    5. Evidence Retention (10% weight) - Matches documentation and evidence storage
    
    Each dimension is scored independently, then combined using weighted formula:
    Total Score = 0.25*System + 0.25*Activity + 0.20*Frequency + 0.20*TriggerResponse + 0.10*Evidence
    """
    
    # Dimension weights (must sum to 1.0)
    # Updated weights to prioritize functional equivalence over generic patterns
    # CRITICAL: Control purpose is highest weight - intent matters most
    WEIGHT_CONTROL_PURPOSE = 0.30  # HIGHEST - control objective/purpose matching (was 0.25)
    WEIGHT_SYSTEM = 0.20           # Reduced - still important but less than purpose (was 0.30)
    WEIGHT_CONTROL_OUTCOME = 0.15  # NEW - control action/outcome matching (release vs block)
    WEIGHT_LIFECYCLE_STAGE = 0.15  # Lifecycle stage matching (acquisition vs portfolio)
    WEIGHT_DATA_DOMAIN = 0.10      # Data domain matching (application vs payment vs portfolio)
    WEIGHT_ACTIVITY = 0.05         # Reduced further - less important than purpose/outcome (was 0.08)
    WEIGHT_RISK_DOMAIN = 0.03      # Reduced - risk category matching (was 0.07)
    WEIGHT_FREQUENCY = 0.02        # Reduced - generic pattern (was 0.03)
    WEIGHT_TRIGGER_RESPONSE = 0.00 # Removed - too generic (was 0.02)
    WEIGHT_EVIDENCE = 0.00         # Removed - too generic
    
    # Confidence thresholds for production use
    # These thresholds determine if a control is "existing" vs "new"
    THRESHOLD_EXACT_DUPLICATE = 0.99      # 99-100%: Exact duplicate
    THRESHOLD_NEAR_DUPLICATE = 0.90       # 90-98%: Near duplicate (likely same control)
    THRESHOLD_EXISTING = 0.75             # 75-89%: Existing similar control
    THRESHOLD_SIMILAR = 0.60              # 60-74%: Somewhat similar
    # <60%: New control
    
    def __init__(self, enable_logging: bool = True):
        """
        Initialize the ControlMatcher for production use.
        
        Args:
            enable_logging: Enable logging for production monitoring (default: True)
        """
        # TF-IDF vectorizer for semantic text matching
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 3),  # Unigrams, bigrams, and trigrams for context
            min_df=1,
            max_df=0.95
        )
        
        # Base similarity vectorizer (for overall text similarity)
        self.base_vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 3),
            min_df=1,
            max_df=0.95
        )
        
        self.control_data = None
        self.vectorized_controls = None
        self.control_records = None
        self.enable_logging = enable_logging
        
        # Semantic similarity model (sentence transformers - like ChatGPT uses)
        # Use shared singleton model to avoid loading on every matcher instance
        self.semantic_model, self.use_semantic_similarity = get_shared_semantic_model()
        self.semantic_embeddings = None
        
        if not self.use_semantic_similarity and self.enable_logging:
            logger.info("Using TF-IDF only (semantic model not available)")
        
        # Performance optimization: Cache for frequently accessed data
        self._attribute_cache = {}
        self._similarity_cache = {}
        
        # Semantic synonym groups for better matching (like ChatGPT understands)
        # These help match semantically equivalent terms
        self.semantic_synonyms = {
            # Income/Data related
            'income': ['income', 'income data', 'income updates', 'income-related', 'income information', 'income records'],
            'compare': ['compare', 'compares', 'comparison', 'reconcile', 'reconciles', 'reconciliation', 'cross-reference'],
            'mismatch': ['mismatch', 'mismatches', 'discrepancy', 'discrepancies', 'difference', 'differences', 'variance'],
            'error': ['error', 'errors', 'flag', 'flags', 'flagged', 'anomaly', 'anomalies', 'exception', 'exceptions'],
            'investigate': ['investigate', 'investigates', 'investigation', 'investigating', 'review', 'reviews', 'examine'],
            'update': ['update', 'updates', 'updating', 'remediate', 'remediates', 'remediation', 'fix', 'fixes', 'correct'],
            'store': ['store', 'stored', 'stores', 'storage', 'retain', 'retained', 'retains', 'document', 'documented'],
        }
        
        # Control domain/intent classification (CRITICAL for preventing false positives)
        # This distinguishes Privacy, Identity Verification, Data Quality, Fraud, etc.
        self.control_domains = {
            'privacy_compliance': {
                'keywords': ['do not call', 'do not mail', 'opt-out', 'opt out', 'suppressed', 'suppression', 
                            'dnc', 'dnt', 'privacy', 'privacy management', 'privacysync', 'marketing suppression',
                            'campaign blocking', 'registry', 'registries'],
                'systems': ['privacysync', 'crm', 'marketing'],
                'exclude': ['ssn', 'tin', 'identity', 'kyc', 'verification', 'verify', 'ssa']
            },
            'identity_verification': {
                'keywords': ['ssn', 'social security', 'tin', 'tax id', 'identity verification', 'id verification',
                            'kyc', 'know your customer', 'document verification', 'id document', 'verifynet',
                            'ssa', 'dead file', 'deceased', 'validity score', 'format check'],
                'systems': ['verifynet', 'onboarding', 'identity'],
                'exclude': ['privacy', 'opt-out', 'suppression', 'do not call', 'marketing']
            },
            'data_quality': {
                'keywords': ['fill rate', 'data quality', 'dq', 'completeness', 'missing attributes', 
                            'transunion', 'tu', 'non-tu', 'acquisition attributes', 'data accuracy',
                            'anomalous data', 'data anomaly', 'magenta dq', 'fill rate check'],
                'systems': ['magenta dq', 'magenta', 'dq', 'data quality'],
                'exclude': ['fraud', 'behavioral', 'transaction velocity', 'spending patterns', 
                           'apr', 'step-up', 'stepup', 'pricing', 'interest calculation', 'ratesync']
            },
            'fraud_monitoring': {
                'keywords': ['fraud', 'behavioral monitoring', 'transaction velocity', 'spending patterns',
                            'merchant categories', 'risk scores', 'fraud detection', 'suspicious activity',
                            'ml models', 'machine learning', 'fraud scoring'],
                'systems': ['prism', 'fraud detection', 'risk engine'],
                'exclude': ['data quality', 'fill rate', 'completeness', 'acquisition attributes']
            },
            'credit_risk': {
                'keywords': ['income', 'income accuracy', 'income updates', 'credit decision', 'credit risk',
                            'partner income', 'income comparison', 'income reconciliation'],
                'systems': ['magenta', 'credit'],
                'exclude': ['fraud', 'privacy', 'opt-out']
            },
            'product_operations': {
                'keywords': ['apr', 'annual percentage rate', 'step-up', 'step up', 'promotional apr', 
                            'standard apr', 'apr transition', 'pricing logic', 'rate sync', 'ratesync',
                            'stepupgen', 'product operations', 'interest calculation', 'apr update',
                            'variable rate', 'fixed rate', 'rate index', 'prime rate'],
                'systems': ['stepupgen', 'ratesync', 'core banking', 'product'],
                'exclude': ['data quality', 'fill rate', 'completeness', 'acquisition attributes', 'transunion', 'tu']
            },
            'authorization_lifecycle': {
                'keywords': ['pre-authorization', 'preauth', 'pre auth', 'authorization expiry',
                            'authorization expiration', 'otb', 'open-to-buy', 'hold release',
                            'authorization hold', 'merchant category expiry', 'target expiry date',
                            'release otb', 'expire authorization', 'authorization lifecycle'],
                'systems': ['coreswitch', 'authorization engine', 'ig card', 'authorization'],
                'exclude': ['hard block', 'fraud', 'suspicious activity', 'decline transaction', 
                           'systemic block', 'security enforcement', 'mfa', 'multi-factor', 'authentication']
            },
            'transaction_processing': {
                'keywords': ['transaction processing', 'transaction processing rules', 'card transaction',
                            'merchant category', 'merchant transaction', 'transaction lifecycle',
                            'card processing', 'payment processing', 'transaction settlement',
                            'authorization processing', 'card authorization', 'transaction rules'],
                'systems': ['ig card', 'coreswitch', 'transaction processing', 'card system'],
                'exclude': ['mfa', 'multi-factor authentication', 'authentication', 'identity verification',
                           'customer authentication', 'access control', 'security challenge', 'out-of-band',
                           'device risk', 'servicing platform', 'secureaccess']
            },
            'authentication_security': {
                'keywords': ['mfa', 'multi-factor authentication', 'authentication', 'customer authentication',
                            'access control', 'security challenge', 'out-of-band', 'device risk',
                            'identity verification', 'secureaccess', 'servicing platform', 'high-risk servicing',
                            'address change', 'card replacement', 'access breach', 'it security'],
                'systems': ['secureaccess', 'servicing platform', 'authentication', 'mfa service'],
                'exclude': ['transaction processing', 'authorization expiry', 'otb', 'open-to-buy',
                           'merchant category', 'transaction rules', 'card transaction processing',
                           'authorization lifecycle', 'hold release']
            },
            'compliance_regulatory': {
                'keywords': ['compliance', 'regulatory compliance', 'regulation', 'regulatory', 'udapp', 'regulation z',
                            'regulation e', 'tila', 'fcra', 'state regulations', 'federal regulations', 'regulatory requirements',
                            'compliance score', 'legal compliance', 'regulatory impact', 'regulatory deadline',
                            'compliance models', 'compliance checklist', 'regulatory liaison', 'regulatory affairs'],
                'systems': ['adcheck', 'complianceportal', 'compliancetrack', 'regtrack', 'statecan', 'govportal',
                           'docverify', 'legallex', 'reglibrary', 'exammanager', 'thomsonreuters'],
                'exclude': ['fraud detection', 'fraud monitoring', 'transaction velocity', 'credit decision',
                           'data quality', 'fill rate']
            },
            'dispute_operations': {
                'keywords': ['dispute', 'dispute operations', 'dispute ops', 'billing error', 'billing error claim',
                            'regulatory deadline', 'case management', 'dispute resolution', 'dispute tracking',
                            'reg e', 'regulation e', 'tila', 'deadline', 'sla', 'aging limit'],
                'systems': ['resolver', 'casetrack', 'servicenow', 'pegasystems', 'workflow'],
                'exclude': ['fraud', 'fraud detection', 'authentication', 'mfa', 'transaction processing']
            },
            'vendor_risk': {
                'keywords': ['vendor risk', 'third-party', 'third party', 'service provider', 'vendor management',
                            'soc 1', 'soc 2', 'soc 2 type ii', 'vendor audit', 'vendor compliance',
                            'partner audit', 'partnership agreement', 'vendor performance', 'vendor adherence',
                            'critical vendor', 'vendor stability'],
                'systems': ['compliancehub', 'vendoraudit', 'partnervault', 'slatracker', 'visualcompliance',
                           'securaudit'],
                'exclude': ['credit decision', 'fraud detection', 'transaction processing']
            },
            'financial_accounting': {
                'keywords': ['financial', 'accounting', 'finance', 'ledger', 'interest accrual', 'fee posting',
                            'fee calculation', 'reconciliation', 'general ledger', 'sub-ledger', 'variance',
                            'financial ratio', 'debt-to-equity', 'covenant', 'treasury', 'billing ops',
                            'accounts payable', 'refund', 'pro-rated refund', 'annual fee'],
                'systems': ['ledgermaster', 'blackline', 'feengine', 'corebanking', 'billing', 'control-m',
                           'covenantpulse'],
                'exclude': ['fraud', 'authentication', 'transaction processing']
            },
            'operational_risk': {
                'keywords': ['operational', 'system health', 'uptime', 'latency', 'error rates', 'connectivity',
                            'system stability', 'monitoring', 'infrastructure', 'network', 'it operations',
                            'system config', 'desktop security', 'encryption', 'device compliance',
                            'telephony', 'recorder', 'workstation'],
                'systems': ['solarwinds', 'sentinel', 'sccm', 'verint', 'snow', 'intune', 'sitescope',
                           'splunk', 'observability'],
                'exclude': ['fraud', 'credit decision', 'compliance review']
            },
            'model_risk': {
                'keywords': ['model risk', 'model performance', 'credit scoring model', 'statistical test',
                            'bias', 'accuracy score', 'demographic parity', 'predictive power', 'model validation',
                            'model performance data'],
                'systems': ['modelvalidator', 'modelrisk'],
                'exclude': ['fraud detection', 'transaction processing']
            }
        }
        
        # Pre-compiled regex patterns for attribute extraction
        self._compile_patterns()
        
        if self.enable_logging:
            logger.info("ControlMatcher initialized for production use")
    
    def _compile_patterns(self):
        """Compile regex patterns for extracting structured attributes from control descriptions"""
        
        # System/Application patterns - common system names and patterns
        # Matches capitalized system names, common applications, and quoted system names
        self.system_patterns = [
            re.compile(r'\b([A-Z][a-zA-Z]+)\b', re.IGNORECASE),  # Capitalized words (likely system names)
            re.compile(r'\bin\s+([A-Z][a-zA-Z]+)\b', re.IGNORECASE),  # "in SystemName"
            re.compile(r'\b(?:system|application|platform|tool)\s+([A-Z][a-zA-Z]+)\b', re.IGNORECASE),
            re.compile(r'\b([A-Z][a-zA-Z]+)\s+(?:system|application|platform|tool)\b', re.IGNORECASE),
        ]
        
        # Frequency patterns - matches common frequency indicators
        self.frequency_patterns = [
            (re.compile(r'\bdaily\b', re.IGNORECASE), 'Daily'),
            (re.compile(r'\bweekly\b', re.IGNORECASE), 'Weekly'),
            (re.compile(r'\bmonthly\b', re.IGNORECASE), 'Monthly'),
            (re.compile(r'\bquarterly\b', re.IGNORECASE), 'Quarterly'),
            (re.compile(r'\bannually\b', re.IGNORECASE), 'Annually'),
            (re.compile(r'\bcontinuous\b', re.IGNORECASE), 'Continuous'),
            (re.compile(r'\breal.?time\b', re.IGNORECASE), 'Real-time'),
            (re.compile(r'\b(?:on|upon)\s+(?:request|demand)\b', re.IGNORECASE), 'On-demand'),
        ]
        
        # Activity type patterns - matches control activity verbs and phrases
        self.activity_patterns = [
            (re.compile(r'\b(?:compare|comparison|compares)\b', re.IGNORECASE), 'comparison'),
            (re.compile(r'\b(?:reconcile|reconciliation|reconciles)\b', re.IGNORECASE), 'reconciliation'),
            (re.compile(r'\b(?:monitor|monitoring|monitors)\b', re.IGNORECASE), 'monitoring'),
            (re.compile(r'\b(?:review|reviews|reviewing)\b', re.IGNORECASE), 'review'),
            (re.compile(r'\b(?:validate|validation|validates)\b', re.IGNORECASE), 'validation'),
            (re.compile(r'\b(?:verify|verification|verifies)\b', re.IGNORECASE), 'verification'),
            (re.compile(r'\b(?:test|testing|tests)\b', re.IGNORECASE), 'testing'),
            (re.compile(r'\b(?:audit|auditing|audits)\b', re.IGNORECASE), 'auditing'),
            (re.compile(r'\b(?:identif|identifies|identification)\b', re.IGNORECASE), 'identification'),
            (re.compile(r'\b(?:detect|detection|detects)\b', re.IGNORECASE), 'detection'),
        ]
        
        # Trigger & Response patterns - matches error detection and remediation
        self.trigger_response_patterns = [
            (re.compile(r'\b(?:error|errors|mismatch|mismatches|discrepancy|discrepancies|exception|exceptions)\b', re.IGNORECASE), 'error_detection'),
            (re.compile(r'\b(?:flag|flags|flagged|flagging)\b', re.IGNORECASE), 'flagging'),
            (re.compile(r'\b(?:investigate|investigates|investigation|investigating)\b', re.IGNORECASE), 'investigation'),
            (re.compile(r'\b(?:remediate|remediates|remediation|remediating|fix|fixes|correct|corrects)\b', re.IGNORECASE), 'remediation'),
            (re.compile(r'\b(?:update|updates|updating|manually\s+update)\b', re.IGNORECASE), 'update'),
            (re.compile(r'\b(?:resolve|resolves|resolution|resolving)\b', re.IGNORECASE), 'resolution'),
        ]
        
        # Evidence retention patterns - matches documentation and storage
        self.evidence_patterns = [
            (re.compile(r'\b(?:store|stored|stores|storage)\b', re.IGNORECASE), 'storage'),
            (re.compile(r'\b(?:document|documented|documents|documentation)\b', re.IGNORECASE), 'documentation'),
            (re.compile(r'\b(?:retain|retained|retains|retention)\b', re.IGNORECASE), 'retention'),
            (re.compile(r'\b(?:confluence|sharepoint|database|system|log|logs)\b', re.IGNORECASE), 'system_storage'),
            (re.compile(r'\b(?:record|records|recorded|recording)\b', re.IGNORECASE), 'recording'),
            (re.compile(r'\b(?:evidence|artifacts|results|outcomes)\b', re.IGNORECASE), 'evidence'),
        ]
        
        # Control purpose/objective patterns - domain-specific terms that indicate control purpose
        # These are critical for functional equivalence matching
        self.purpose_patterns = [
            # Income/Credit related
            (re.compile(r'\b(?:income|incomes|income\s+data|income\s+accuracy|income\s+updates?)\b', re.IGNORECASE), 'income_accuracy'),
            (re.compile(r'\b(?:credit\s+decision|credit\s+risk|credit\s+decision\s+accuracy)\b', re.IGNORECASE), 'credit_decision'),
            (re.compile(r'\b(?:partner\s+income|partner.*income|income.*partner)\b', re.IGNORECASE), 'partner_income'),
            
            # Data Quality / Fill Rate / Acquisition Attributes (NEW - critical for this use case)
            (re.compile(r'\b(?:fill\s+rate|fill\s+rates?|fill\s+rate\s+check)\b', re.IGNORECASE), 'fill_rate_check'),
            (re.compile(r'\b(?:acquisition\s+attributes?|acq\s+attributes?)\b', re.IGNORECASE), 'acquisition_attributes'),
            (re.compile(r'\b(?:data\s+quality|dq|data\s+quality\s+validation)\b', re.IGNORECASE), 'data_quality'),
            (re.compile(r'\b(?:transunion|tu\b|non.?tu|non\s+transunion)\b', re.IGNORECASE), 'credit_bureau_data'),
            (re.compile(r'\b(?:data\s+completeness|completeness\s+check|missing\s+attributes?)\b', re.IGNORECASE), 'data_completeness'),
            (re.compile(r'\b(?:anomalous\s+data|anomalous\s+attributes?|data\s+anomalies?)\b', re.IGNORECASE), 'data_anomaly_detection'),
            
            # Identity/KYC related
            (re.compile(r'\b(?:kyc|know\s+your\s+customer|identity\s+verification|identity\s+check)\b', re.IGNORECASE), 'kyc_verification'),
            (re.compile(r'\b(?:ssn|social\s+security|ssn\s+verification)\b', re.IGNORECASE), 'ssn_verification'),
            (re.compile(r'\b(?:id\s+document|id\s+authenticity|document\s+verification)\b', re.IGNORECASE), 'id_verification'),
            (re.compile(r'\b(?:watchlist|watch\s+list|sanctions\s+list)\b', re.IGNORECASE), 'watchlist_check'),
            
            # Fraud/Behavioral monitoring (distinct from data quality)
            (re.compile(r'\b(?:fraud\s+monitoring|fraud\s+detection|behavioral\s+monitoring)\b', re.IGNORECASE), 'fraud_monitoring'),
            (re.compile(r'\b(?:transaction\s+velocity|spending\s+patterns?|merchant\s+categories?)\b', re.IGNORECASE), 'transaction_monitoring'),
            (re.compile(r'\b(?:risk\s+scores?|ml\s+models?|machine\s+learning)\b', re.IGNORECASE), 'fraud_scoring'),
            
            # Data integrity/reconciliation
            (re.compile(r'\b(?:data\s+integrity|data\s+accuracy)\b', re.IGNORECASE), 'data_integrity'),
            (re.compile(r'\b(?:reconcile|reconciliation|reconciles)\b', re.IGNORECASE), 'reconciliation'),
            (re.compile(r'\b(?:compare|comparison|compares)\b', re.IGNORECASE), 'comparison'),
            
            # Master Data Management (distinct from data quality checks)
            (re.compile(r'\b(?:golden\s+record|mdm|master\s+data|data\s+synchronization)\b', re.IGNORECASE), 'master_data_management'),
            
            # Compliance/Regulatory
            (re.compile(r'\b(?:fcra|fair\s+credit\s+reporting|credit\s+reporting)\b', re.IGNORECASE), 'fcra_compliance'),
            (re.compile(r'\b(?:udapp|unfair\s+deceptive|disclosure)\b', re.IGNORECASE), 'udapp_compliance'),
            (re.compile(r'\b(?:opt.?out|do\s+not\s+call|privacy|suppression|dnc|dnt|do\s+not\s+mail)\b', re.IGNORECASE), 'privacy_compliance'),
            
            # Privacy/DNC specific (distinct from identity verification)
            (re.compile(r'\b(?:privacy\s+management|privacysync|marketing\s+suppression|campaign\s+blocking)\b', re.IGNORECASE), 'privacy_optout'),
            (re.compile(r'\b(?:national\s+registry|registries|opt.?out\s+files?)\b', re.IGNORECASE), 'privacy_registry'),
            
            # Identity/SSN Verification (distinct from privacy)
            (re.compile(r'\b(?:ssn\s+validation|ssn\s+verification|tin\s+validation|tax\s+id)\b', re.IGNORECASE), 'identity_validation'),
            (re.compile(r'\b(?:verifynet|ssa\s+issuance|dead.?file|deceased\s+status)\b', re.IGNORECASE), 'identity_verification'),
            (re.compile(r'\b(?:validity\s+score|format\s+check|9.?digit|numeric\s+format)\b', re.IGNORECASE), 'identity_format_check'),
            
            # Portfolio Performance / Post-Onboarding (distinct from acquisition data quality)
            (re.compile(r'\b(?:never\s+pay|np\s+accounts?|default\s+identification)\b', re.IGNORECASE), 'default_detection'),
            (re.compile(r'\b(?:vintage|roll.?rate|rollrate|delinquency\s+roll)\b', re.IGNORECASE), 'portfolio_performance'),
            (re.compile(r'\b(?:billing\s+cycle|payment\s+behavior|payment\s+patterns?)\b', re.IGNORECASE), 'payment_monitoring'),
            (re.compile(r'\b(?:apr\s+transition|step.?up\s+apr|pricing\s+logic)\b', re.IGNORECASE), 'pricing_operations'),
            (re.compile(r'\b(?:portfolio\s+performance|portfolio\s+analytics|credit\s+performance)\b', re.IGNORECASE), 'portfolio_analytics'),
            
            # Authorization lifecycle (expiry/release) - CRITICAL for distinguishing from blocking
            (re.compile(r'\b(?:authorization\s+expiry|authorization\s+expiration|pre.?auth\s+expiry|pre.?authorization\s+expiry)\b', re.IGNORECASE), 'authorization_expiry'),
            (re.compile(r'\b(?:otb|open.?to.?buy|available\s+balance)\b', re.IGNORECASE), 'funds_availability'),
            (re.compile(r'\b(?:hold\s+release|release\s+hold|authorization\s+hold\s+release|release\s+authorization\s+hold)\b', re.IGNORECASE), 'hold_release'),
            (re.compile(r'\b(?:merchant\s+category\s+expiry|target\s+expiry\s+date|expiry\s+timeline)\b', re.IGNORECASE), 'authorization_expiry'),
            
            # Authorization blocking (fraud/security) - CRITICAL: distinct from lifecycle
            (re.compile(r'\b(?:hard\s+block|systemic\s+block|authorization\s+block)\b', re.IGNORECASE), 'authorization_blocking'),
            (re.compile(r'\b(?:decline\s+authorization|block\s+authorization|authorization\s+decline)\b', re.IGNORECASE), 'authorization_blocking'),
            
            # Transaction processing (CRITICAL: distinct from authentication/security)
            (re.compile(r'\b(?:transaction\s+processing|card\s+transaction\s+processing|transaction\s+processing\s+rules)\b', re.IGNORECASE), 'transaction_processing'),
            (re.compile(r'\b(?:merchant\s+category|merchant\s+transaction|transaction\s+lifecycle|card\s+processing)\b', re.IGNORECASE), 'transaction_processing'),
            (re.compile(r'\b(?:payment\s+processing|transaction\s+settlement|authorization\s+processing)\b', re.IGNORECASE), 'transaction_processing'),
            
            # Authentication/Security (CRITICAL: distinct from transaction processing)
            (re.compile(r'\b(?:mfa|multi.?factor\s+authentication|multi.?factor\s+auth)\b', re.IGNORECASE), 'authentication_security'),
            (re.compile(r'\b(?:customer\s+authentication|access\s+control|security\s+challenge)\b', re.IGNORECASE), 'authentication_security'),
            (re.compile(r'\b(?:out.?of.?band|oob|device\s+risk|high.?risk\s+servicing)\b', re.IGNORECASE), 'authentication_security'),
            (re.compile(r'\b(?:address\s+change|card\s+replacement|servicing\s+event|servicing\s+platform)\b', re.IGNORECASE), 'authentication_security'),
            (re.compile(r'\b(?:secureaccess|it\s+security|access\s+breach|authentication\s+breach)\b', re.IGNORECASE), 'authentication_security'),
            
            # Compliance & Regulatory (NEW - based on actual patterns)
            (re.compile(r'\b(?:compliance\s+score|compliance\s+status|regulatory\s+compliance|regulatory\s+impact)\b', re.IGNORECASE), 'compliance_regulatory'),
            (re.compile(r'\b(?:regulation\s+z|regulation\s+e|regulation\s+z\s+requirements|tila)\b', re.IGNORECASE), 'compliance_regulatory'),
            (re.compile(r'\b(?:udapp|fcra|fair\s+credit\s+reporting|regulatory\s+deadline)\b', re.IGNORECASE), 'compliance_regulatory'),
            (re.compile(r'\b(?:compliance\s+models|compliance\s+checklist|legal\s+compliance|regulatory\s+affairs)\b', re.IGNORECASE), 'compliance_regulatory'),
            (re.compile(r'\b(?:regulatory\s+liaison|regulatory\s+relations|state\s+regulations|federal\s+regulations)\b', re.IGNORECASE), 'compliance_regulatory'),
            
            # Dispute Operations (NEW - based on actual patterns)
            (re.compile(r'\b(?:dispute\s+operations|dispute\s+ops|billing\s+error\s+claim|customer\s+disputes)\b', re.IGNORECASE), 'dispute_operations'),
            (re.compile(r'\b(?:dispute\s+resolution|dispute\s+tracking|dispute\s+sla|case\s+management)\b', re.IGNORECASE), 'dispute_operations'),
            (re.compile(r'\b(?:regulation\s+e\s+deadline|tila\s+deadline|aging\s+limit|regulatory\s+deadline)\b', re.IGNORECASE), 'dispute_operations'),
            
            # Vendor Risk (NEW - based on actual patterns)
            (re.compile(r'\b(?:vendor\s+risk|third.?party\s+risk|third.?party\s+service\s+provider|vendor\s+management)\b', re.IGNORECASE), 'vendor_risk'),
            (re.compile(r'\b(?:soc\s+1|soc\s+2|soc\s+2\s+type\s+ii|vendor\s+audit|vendor\s+compliance)\b', re.IGNORECASE), 'vendor_risk'),
            (re.compile(r'\b(?:partner\s+audit|partnership\s+agreement|vendor\s+performance|vendor\s+stability)\b', re.IGNORECASE), 'vendor_risk'),
            (re.compile(r'\b(?:critical\s+vendor|critical\s+service\s+provider|vendor\s+adherence)\b', re.IGNORECASE), 'vendor_risk'),
            
            # Financial & Accounting (NEW - based on actual patterns)
            (re.compile(r'\b(?:financial\s+ratio|debt.?to.?equity|covenant|treasury|billing\s+ops)\b', re.IGNORECASE), 'financial_accounting'),
            (re.compile(r'\b(?:interest\s+accrual|fee\s+posting|fee\s+calculation|general\s+ledger|sub.?ledger)\b', re.IGNORECASE), 'financial_accounting'),
            (re.compile(r'\b(?:reconciliation|variance|accounts\s+payable|refund|pro.?rated\s+refund|annual\s+fee)\b', re.IGNORECASE), 'financial_accounting'),
            
            # Operational Risk (NEW - based on actual patterns)
            (re.compile(r'\b(?:system\s+health|uptime|latency|error\s+rates|connectivity|system\s+stability)\b', re.IGNORECASE), 'operational_risk'),
            (re.compile(r'\b(?:it\s+operations|system\s+config|desktop\s+security|encryption|device\s+compliance)\b', re.IGNORECASE), 'operational_risk'),
            (re.compile(r'\b(?:telephony|recorder|workstation|infrastructure\s+monitoring)\b', re.IGNORECASE), 'operational_risk'),
            
            # Model Risk (NEW - based on actual patterns)
            (re.compile(r'\b(?:model\s+risk|model\s+performance|credit\s+scoring\s+model|statistical\s+test)\b', re.IGNORECASE), 'model_risk'),
            (re.compile(r'\b(?:model\s+bias|model\s+accuracy|demographic\s+parity|predictive\s+power|model\s+validation)\b', re.IGNORECASE), 'model_risk'),
        ]
        
        # Entity extraction patterns (NER) - Domain-specific terms that indicate control type
        # These help detect key entities that differentiate controls
        self.entity_patterns = {
            'transaction_entities': [
                'pre-authorization', 'preauth', 'pre auth', 'otb', 'open-to-buy', 'open to buy',
                'merchant category', 'transaction processing', 'card transaction', 'authorization expiry',
                'hold release', 'authorization hold', 'transaction rules', 'card processing'
            ],
            'authentication_entities': [
                'mfa', 'multi-factor authentication', 'multi factor auth', 'customer authentication',
                'access control', 'security challenge', 'out-of-band', 'oob', 'device risk',
                'address change', 'card replacement', 'servicing event', 'secureaccess', 'it security'
            ],
            'fraud_entities': [
                'fraud', 'fraud detection', 'fraud monitoring', 'suspicious activity', 'behavioral monitoring',
                'transaction velocity', 'spending patterns', 'risk scores', 'fraud scoring'
            ],
            'data_quality_entities': [
                'fill rate', 'data quality', 'completeness', 'missing attributes', 'data accuracy',
                'transunion', 'tu', 'non-tu', 'acquisition attributes', 'data anomaly'
            ]
        }
        
        # Control outcome/action patterns - CRITICAL for distinguishing opposite actions
        # These detect what the control actually DOES (release vs block, allow vs deny)
        self.outcome_patterns = [
            # Release/Allow actions (positive outcomes)
            (re.compile(r'\b(?:release|releases|released|releasing)\b', re.IGNORECASE), 'action_release'),
            (re.compile(r'\b(?:expire|expires|expired|expiring|expiry)\b', re.IGNORECASE), 'action_expire'),
            (re.compile(r'\b(?:allow|allows|allowed|allowing)\b', re.IGNORECASE), 'action_allow'),
            (re.compile(r'\b(?:approve|approves|approved|approving|approval)\b', re.IGNORECASE), 'action_approve'),
            (re.compile(r'\b(?:enable|enables|enabled|enabling)\b', re.IGNORECASE), 'action_enable'),
            
            # Block/Deny actions (negative outcomes)
            (re.compile(r'\b(?:block|blocks|blocked|blocking|hard\s+block)\b', re.IGNORECASE), 'action_block'),
            (re.compile(r'\b(?:decline|declines|declined|declining|declination)\b', re.IGNORECASE), 'action_decline'),
            (re.compile(r'\b(?:deny|denies|denied|denying|denial)\b', re.IGNORECASE), 'action_deny'),
            (re.compile(r'\b(?:reject|rejects|rejected|rejecting|rejection)\b', re.IGNORECASE), 'action_reject'),
            (re.compile(r'\b(?:prevent|prevents|prevented|preventing|prevention)\b', re.IGNORECASE), 'action_prevent'),
            (re.compile(r'\b(?:stop|stops|stopped|stopping)\b', re.IGNORECASE), 'action_stop'),
        ]
        
        # Lifecycle stage patterns - CRITICAL for matching
        # Distinguishes acquisition/onboarding from post-onboarding/portfolio controls
        self.lifecycle_patterns = [
            # Acquisition/Onboarding stage (pre- or early post-decision)
            (re.compile(r'\b(?:acquisition|acq|onboarding|application|applicant|origination)\b', re.IGNORECASE), 'acquisition_stage'),
            (re.compile(r'\b(?:day.?2|day.?62|early\s+lifecycle|pre.?decision|post.?decision)\b', re.IGNORECASE), 'early_lifecycle'),
            (re.compile(r'\b(?:application\s+attributes?|acq\s+attributes?|origination\s+data)\b', re.IGNORECASE), 'acquisition_data'),
            
            # Post-Onboarding/Portfolio stage (months after origination)
            (re.compile(r'\b(?:billing\s+cycle|payment\s+cycle|account\s+lifecycle)\b', re.IGNORECASE), 'post_onboarding'),
            (re.compile(r'\b(?:portfolio|vintage|roll.?rate|delinquency|default)\b', re.IGNORECASE), 'portfolio_stage'),
            (re.compile(r'\b(?:months?\s+after|post.?origination|established\s+accounts?)\b', re.IGNORECASE), 'post_onboarding'),
        ]
        
        # Data domain patterns - distinguishes application data from payment/portfolio data
        self.data_domain_patterns = [
            # Application/Acquisition data
            (re.compile(r'\b(?:application\s+attributes?|acq\s+attributes?|origination\s+attributes?)\b', re.IGNORECASE), 'application_data'),
            (re.compile(r'\b(?:transunion|tu\s+data|non.?tu|credit\s+bureau\s+attributes?)\b', re.IGNORECASE), 'application_data'),
            (re.compile(r'\b(?:fill\s+rate|completeness|missing\s+attributes?)\b', re.IGNORECASE), 'application_data'),
            
            # Payment/Transaction data
            (re.compile(r'\b(?:payment\s+behavior|payment\s+patterns?|transaction\s+data)\b', re.IGNORECASE), 'payment_data'),
            (re.compile(r'\b(?:billing\s+data|payment\s+history|transaction\s+history)\b', re.IGNORECASE), 'payment_data'),
            
            # Portfolio/Performance data
            (re.compile(r'\b(?:portfolio\s+data|vintage\s+data|performance\s+metrics?)\b', re.IGNORECASE), 'portfolio_data'),
            (re.compile(r'\b(?:delinquency\s+data|default\s+data|roll.?rate\s+data)\b', re.IGNORECASE), 'portfolio_data'),
        ]
        
        # Risk domain keywords - helps match risk categories
        self.risk_domain_patterns = [
            (re.compile(r'\b(?:credit\s+risk|credit\s+decision|credit\s+bureau|credit\s+acquisition)\b', re.IGNORECASE), 'credit_risk'),
            (re.compile(r'\b(?:operational\s+risk|operational)\b', re.IGNORECASE), 'operational_risk'),
            (re.compile(r'\b(?:compliance\s+risk|compliance|regulatory)\b', re.IGNORECASE), 'compliance_risk'),
            (re.compile(r'\b(?:data\s+integrity|data\s+quality|data\s+accuracy|data\s+completeness|data\s+quality\s+validation)\b', re.IGNORECASE), 'data_integrity_risk'),
            (re.compile(r'\b(?:privacy\s+risk|privacy|opt.?out)\b', re.IGNORECASE), 'privacy_risk'),
            (re.compile(r'\b(?:onboarding|kyc|identity)\b', re.IGNORECASE), 'onboarding_risk'),
            (re.compile(r'\b(?:fraud\s+risk|fraud\s+detection|fraud\s+monitoring)\b', re.IGNORECASE), 'fraud_risk'),
            (re.compile(r'\b(?:acquisition\s+integrity|acquisition\s+data|credit\s+acquisition\s+data)\b', re.IGNORECASE), 'acquisition_data_risk'),
        ]
    
    def load_controls_from_file(self, file_path: str, sheet_name: str = 'Sheet1', 
                                description_column: str = 'L') -> pd.DataFrame:
        """
        Load controls from Excel/CSV file
        
        Args:
            file_path: Path to the file
            sheet_name: Name of the sheet to read (for Excel)
            description_column: Column letter containing control descriptions
            
        Returns:
            DataFrame with control data
        """
        try:
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            else:
                df = pd.read_excel(file_path, sheet_name=sheet_name, engine='openpyxl')
            
            # Convert column letter to index
            col_idx = self._column_letter_to_index(description_column)
            
            # Get all columns
            columns = df.columns.tolist()
            
            # Extract control descriptions from specified column
            if col_idx < len(columns):
                desc_col = columns[col_idx]
            else:
                # Try to find a column that might contain descriptions
                desc_col = None
                for col in columns:
                    if 'description' in col.lower() or 'control' in col.lower():
                        desc_col = col
                        break
                
                if desc_col is None:
                    desc_col = columns[0] if columns else None
            
            # Clean and prepare data
            df['control_description'] = df[desc_col].fillna('').astype(str)
            df['control_description_clean'] = df['control_description'].apply(self._clean_text)
            
            # Extract structured attributes for each control
            df['extracted_attributes'] = df['control_description'].apply(self._extract_attributes)
            
            # Store original data
            self.control_data = df
            
            return df
            
        except Exception as e:
            raise ValueError(f"Error loading file: {str(e)}")
    
    def _column_letter_to_index(self, column_letter: str) -> int:
        """Convert Excel column letter (A, B, ..., Z, AA, AB, ...) to 0-based index"""
        column_letter = column_letter.upper()
        result = 0
        for char in column_letter:
            result = result * 26 + (ord(char) - ord('A') + 1)
        return result - 1
    
    def _clean_text(self, text: str) -> str:
        """
        Clean and normalize text for better matching.
        Preserves important context while removing noise.
        This ensures semantic understanding by normalizing variations.
        """
        if not isinstance(text, str):
            return ""
        
        # Remove extra whitespace (including newlines, tabs)
        text = re.sub(r'\s+', ' ', text)
        
        # Normalize common variations
        # Handle common abbreviations and variations
        text = re.sub(r'\b(?:don\'?t|do not)\b', 'do not', text, flags=re.IGNORECASE)
        text = re.sub(r'\b(?:won\'?t|will not)\b', 'will not', text, flags=re.IGNORECASE)
        text = re.sub(r'\b(?:can\'?t|cannot)\b', 'cannot', text, flags=re.IGNORECASE)
        
        # Remove special characters but keep punctuation for context
        # Keep important punctuation that affects meaning
        text = re.sub(r'[^\w\s.,;:!?()-]', ' ', text)
        
        # Normalize to lowercase for case-insensitive matching
        text = text.strip().lower()
        
        # Remove leading/trailing punctuation that doesn't affect meaning
        text = re.sub(r'^[.,;:!?()\s]+|[.,;:!?()\s]+$', '', text)
        
        return text
    
    def _classify_control_domain(self, description: str) -> str:
        """
        Classify control into domain (Privacy, Identity Verification, Data Quality, Fraud, etc.)
        This is CRITICAL for preventing false positives across domains.
        
        Returns:
            Domain name (e.g., 'privacy_compliance', 'identity_verification', 'data_quality')
            or 'unknown' if no clear domain match
        """
        description_lower = description.lower()
        domain_scores = {}
        
        for domain, config in self.control_domains.items():
            score = 0
            # Check for keywords
            for keyword in config['keywords']:
                if keyword in description_lower:
                    score += 2  # Keywords are strong indicators
            
            # Check for systems
            for system in config['systems']:
                if system in description_lower:
                    score += 3  # System names are very strong indicators
            
            # Check for exclusion terms (if present, reduce score)
            for exclude_term in config['exclude']:
                if exclude_term in description_lower:
                    score -= 5  # Strong negative signal
            
            domain_scores[domain] = max(0, score)  # Don't allow negative scores
        
        # Return domain with highest score, or 'unknown' if all scores are 0
        if max(domain_scores.values()) > 0:
            best_domain = max(domain_scores.items(), key=lambda x: x[1])[0]
            return best_domain
        
        return 'unknown'
    
    def _extract_attributes(self, description: str) -> Dict:
        """
        Extract structured attributes from a control description.
        
        This is the core of the enhanced matching - it identifies:
        - Systems/Applications mentioned
        - Frequency indicators
        - Activity types
        - Trigger/Response patterns
        - Evidence retention mentions
        
        Returns a dictionary with extracted attributes for multi-dimensional matching.
        """
        if not isinstance(description, str) or len(description.strip()) < 10:
            return {
                'systems': set(),
                'frequency': None,
                'activities': set(),
                'triggers': set(),
                'responses': set(),
                'evidence': set(),
            }
        
        desc_lower = description.lower()
        desc_original = description  # Keep original for system name extraction
        
        attributes = {
            'systems': set(),
            'frequency': None,
            'activities': set(),
            'triggers': set(),
            'responses': set(),
            'evidence': set(),
            'control_purpose': set(),  # Control objective/purpose
            'risk_domain': set(),       # Risk domain indicators
            'lifecycle_stage': set(),   # Lifecycle stage (acquisition vs portfolio)
            'data_domain': set(),       # Data domain (application vs payment vs portfolio)
            'control_outcome': set(),   # NEW - control action/outcome (release vs block, allow vs deny)
            'domain_entities': set(),    # NEW - extracted domain-specific entities (NER)
            'management_team': None,     # NEW - management team/owner (e.g., "Credit Risk", "Fraud Operations")
        }
        
        # Extract management team/owner - CRITICAL pattern from structured descriptions
        # Pattern: "[Frequency], [Management Team] management runs a process..."
        management_team_patterns = [
            re.compile(r'^[^,]*,\s*([A-Z][a-zA-Z\s&]+?)\s+management\s+(?:runs|operates)', re.IGNORECASE),
            re.compile(r'([A-Z][a-zA-Z\s&]+?)\s+management\s+(?:runs|operates|executes)', re.IGNORECASE),
            re.compile(r'([A-Z][a-zA-Z\s&]+?)\s+Ops?\s+management', re.IGNORECASE),
            re.compile(r'([A-Z][a-zA-Z\s&]+?)\s+team\s+(?:runs|operates)', re.IGNORECASE),
        ]
        
        for pattern in management_team_patterns:
            match = pattern.search(description)
            if match:
                team = match.group(1).strip()
                # Clean up common variations
                team = re.sub(r'\s+', ' ', team)  # Normalize whitespace
                if len(team) > 2 and team.lower() not in ['the', 'a', 'an']:
                    attributes['management_team'] = team
                    break
        
        # Extract domain-specific entities (NER) - CRITICAL for distinguishing controls
        # This helps detect key terms like "pre-auth", "OTB", "MFA", etc.
        for entity_type, entities in self.entity_patterns.items():
            for entity in entities:
                # Use word boundaries for exact entity matching
                entity_pattern = re.compile(r'\b' + re.escape(entity.lower()) + r'\b', re.IGNORECASE)
                if entity_pattern.search(description):
                    attributes['domain_entities'].add(f"{entity_type}:{entity}")
        
        # Extract systems/applications - Based on actual systems found in wallet4.xlsx (100+ systems)
        # Common system names in financial services (exact matches only)
        common_systems = {
            # Credit Risk & Decisioning
            'magenta', 'corebanking', 'coreswitch', 'coredb', 'coresystem',
            
            # Fraud & Security
            'prism', 'guardian', 'idshield', 'falcon', 'secureaccess', 'watchlistpro', 'redflagengine',
            
            # Compliance & Regulatory
            'adcheck', 'complianceportal', 'compliancetrack', 'regtrack', 'statecan', 'govportal',
            'docverify', 'legallex', 'reglibrary', 'exammanager', 'thomsonreuters', 'adreview',
            'noticegen', 'serviceguard', 'policyguard', 'govrelate', 'reglibrary',
            
            # Dispute Operations
            'resolver', 'casetrack', 'servicenow', 'pegasystems',
            
            # Vendor Risk
            'compliancehub', 'vendoraudit', 'partnervault', 'slatracker', 'visualcompliance', 'securaudit',
            
            # Financial & Accounting
            'ledgermaster', 'blackline', 'feengine', 'control-m', 'covenantpulse', 'priceengine',
            'insuresys', 'ratengine', 'pricemaster', 'lettergen', 'letterqc',
            
            # Operational & IT
            'solarwinds', 'sentinel', 'sccm', 'verint', 'snow', 'intune', 'sitescope', 'splunk',
            'sas', 'tableau', 'excel', 'workflowgen', 'visualcompliance',
            
            # Model Risk
            'modelvalidator',
            
            # Marketing & Privacy
            'litmus', 'unica', 'scrubmaster', 'privacysync', 'crm', 'marketingcentral',
            'offervault', 'sprinklr', 'campaignmanager', 'surveyshield',
            
            # Identity & Onboarding
            'verifynet', 'identity verification platform', 'cipverify', 'ethix',
            
            # Other Common Systems
            'sap', 'oracle', 'salesforce', 'jira', 'confluence', 'sharepoint',
            'mdm', 'adminportal', 'launchsync', 'metr2reporter',
            'ncr', 'ariba', 'lettertrack', 'riskview', 'los',
            'dialerpro', 'neustar', 'workday', 'servicecenter',
            'siteimprove', 'levelaccess', 'docuSign', 'observepoint',
            'mailtrack', 'policyhub', 'kofax', 'liveperson', 'strategyManager'
        }
        
        # Check for common systems first (case-insensitive, whole word match)
        for system in common_systems:
            # Use word boundary to avoid partial matches
            if re.search(r'\b' + re.escape(system) + r'\b', desc_lower):
                attributes['systems'].add(system)
        
        # Extract capitalized system names with context patterns (enhanced for structured format)
        # Pattern: "[Management] management runs a process in SystemName"
        system_context_patterns = [
            # CRITICAL: "runs a process in SystemName" - most common pattern in wallet4.xlsx
            re.compile(r'\bruns?\s+(?:a\s+)?(?:process|system|automated\s+process)\s+in\s+([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)?)\b', re.IGNORECASE),
            # Alternative: "operates a process in SystemName"
            re.compile(r'\boperates?\s+(?:a\s+)?(?:process|system)\s+in\s+([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)?)\b', re.IGNORECASE),
            # "in SystemName" or "using SystemName"
            re.compile(r'\b(?:in|using|via|through|from)\s+([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)?)\b', re.IGNORECASE),
            # "SystemName system/platform/tool/portal/engine"
            re.compile(r'\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)?)\s+(?:system|application|platform|tool|portal|engine|manager)\b', re.IGNORECASE),
            # "process in the SystemName" (with article)
            re.compile(r'\bprocess\s+in\s+(?:the\s+)?([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)?)\b', re.IGNORECASE),
        ]
        
        # Common words to exclude (not systems)
        excluded_words = {
            'the', 'and', 'or', 'for', 'with', 'from', 'this', 'that', 'these', 'those',
            'daily', 'weekly', 'monthly', 'continuous', 'per', 'each', 'all', 'any',
            'email', 'team', 'management', 'process', 'system', 'application', 'platform',
            'control', 'data', 'credit', 'risk', 'fraud', 'compliance', 'quality'
        }
        
        for pattern in system_context_patterns:
            matches = pattern.findall(desc_original)
            for match in matches:
                match_lower = match.lower()
                # Filter out common words and very short matches
                if match_lower not in excluded_words and len(match) > 3:
                    # Additional validation: system names are usually proper nouns
                    if match[0].isupper() and not match_lower in excluded_words:
                        attributes['systems'].add(match_lower)
        
        # Extract frequency
        for pattern, freq_label in self.frequency_patterns:
            if pattern.search(description):
                attributes['frequency'] = freq_label
                break
        
        # Extract activity types
        for pattern, activity_type in self.activity_patterns:
            if pattern.search(description):
                attributes['activities'].add(activity_type)
        
        # Extract trigger & response patterns
        for pattern, trigger_type in self.trigger_response_patterns:
            if pattern.search(description):
                if trigger_type in ['error_detection', 'flagging']:
                    attributes['triggers'].add(trigger_type)
                else:
                    attributes['responses'].add(trigger_type)
        
        # Extract evidence retention
        for pattern, evidence_type in self.evidence_patterns:
            if pattern.search(description):
                attributes['evidence'].add(evidence_type)
        
        # Extract control purpose/objective (CRITICAL for functional equivalence)
        for pattern, purpose_type in self.purpose_patterns:
            if pattern.search(description):
                attributes['control_purpose'].add(purpose_type)
        
        # Extract risk domain indicators
        for pattern, risk_domain in self.risk_domain_patterns:
            if pattern.search(description):
                attributes['risk_domain'].add(risk_domain)
        
        # Extract lifecycle stage (CRITICAL for matching)
        for pattern, lifecycle in self.lifecycle_patterns:
            if pattern.search(description):
                attributes['lifecycle_stage'].add(lifecycle)
        
        # Extract data domain (CRITICAL for matching)
        for pattern, data_domain in self.data_domain_patterns:
            if pattern.search(description):
                attributes['data_domain'].add(data_domain)
        
        # Extract control outcome/action (CRITICAL for distinguishing opposite actions)
        for pattern, outcome_type in self.outcome_patterns:
            if pattern.search(description):
                attributes['control_outcome'].add(outcome_type)
        
        return attributes
    
    def load_controls_from_db(self, file_id: int):
        """
        Load controls from database and extract attributes for enhanced matching
        
        Args:
            file_id: ControlFile ID to load controls from
        """
        from .models import ControlRecord
        
        control_records = ControlRecord.objects.filter(control_file_id=file_id).order_by('row_number')
        
        if not control_records.exists():
            raise ValueError(f"No controls found for file_id {file_id}")
        
        # Convert to DataFrame for compatibility
        data = []
        self.control_records = list(control_records)
        
        for record in control_records:
            data.append({
                'id': record.id,
                'control_id': record.control_id,
                'control_name': record.control_name,
                'control_description': record.control_description,
                'control_description_clean': self._clean_text(record.control_description),
                'product': record.product,
                'risk_category': record.risk_category,
                'control_owner': record.control_owner,
                'control_type': record.control_type,
                'frequency': record.frequency,
                'level_of_automation': record.level_of_automation,
            })
        
        self.control_data = pd.DataFrame(data)
        
        # Extract structured attributes for each control
        self.control_data['extracted_attributes'] = self.control_data['control_description'].apply(
            self._extract_attributes
        )
    
    def build_similarity_index(self):
        """
        Build similarity index for all controls using both TF-IDF and semantic embeddings.
        This creates the base semantic similarity index used for initial matching.
        Uses sentence transformers (like ChatGPT) for semantic understanding.
        """
        if self.control_data is None or len(self.control_data) == 0:
            raise ValueError("No control data loaded. Please load controls first.")
        
        # Filter out empty descriptions
        valid_mask = self.control_data['control_description_clean'].str.len() > 10
        valid_descriptions = self.control_data[valid_mask]['control_description_clean'].tolist()
        
        if len(valid_descriptions) == 0:
            raise ValueError("No valid control descriptions found.")
        
        # Build TF-IDF vectors (always used as baseline)
        self.vectorized_controls = self.base_vectorizer.fit_transform(valid_descriptions)
        
        # Build semantic embeddings if available (like ChatGPT uses)
        if self.use_semantic_similarity and self.semantic_model:
            try:
                # Use original descriptions (not cleaned) for better semantic understanding
                original_descriptions = self.control_data[valid_mask]['control_description'].tolist()
                
                # Generate semantic embeddings for all controls
                # This captures meaning, not just keywords (like ChatGPT)
                # Uses the shared model instance (loaded once at server startup)
                if self.enable_logging:
                    logger.info(f"Generating semantic embeddings for {len(original_descriptions)} controls (using shared model)...")
                
                self.semantic_embeddings = self.semantic_model.encode(
                    original_descriptions,
                    convert_to_numpy=True,
                    show_progress_bar=False,  # Don't show progress bar on every query
                    batch_size=32
                )
                
                if self.enable_logging:
                    logger.info(f"Semantic embeddings generated successfully. Shape: {self.semantic_embeddings.shape}")
            except Exception as e:
                print(f"⚠️ Failed to generate semantic embeddings: {str(e)}")
                print("⚠️ Using TF-IDF only")
                if self.enable_logging:
                    logger.warning(f"Failed to generate semantic embeddings: {str(e)}. Using TF-IDF only.")
                self.semantic_embeddings = None
                self.use_semantic_similarity = False
        else:
            print("⚠️ Semantic embeddings NOT being used (sentence-transformers not available or failed to load)")
            print("⚠️ Using TF-IDF only - results may be less accurate")
    
    def _score_management_team_match(self, input_attrs: Dict, control_attrs: Dict) -> Tuple[float, str]:
        """
        Score management team/owner matching (10% weight - NEW).
        
        Management team alignment is a strong signal for control intent.
        Same management team often indicates related controls.
        
        Returns:
            Tuple of (score 0-1.0, explanation string)
        """
        input_team = input_attrs.get('management_team')
        control_team = control_attrs.get('management_team')
        
        if not input_team and not control_team:
            return 0.5, "No management team indicators found"
        
        if not input_team or not control_team:
            return 0.3, f"Partial management team information. Input: {input_team or 'none'}, Control: {control_team or 'none'}"
        
        # Normalize for comparison (case-insensitive, handle variations)
        input_normalized = input_team.lower().strip()
        control_normalized = control_team.lower().strip()
        
        # Exact match
        if input_normalized == control_normalized:
            return 1.0, f"Exact management team match: {input_team}"
        
        # Partial match (contains similar terms)
        # Split into words and check overlap
        input_words = set(input_normalized.split())
        control_words = set(control_normalized.split())
        
        # Remove common words
        common_words = {'management', 'ops', 'operations', 'team', 'and', 'the', 'of'}
        input_words -= common_words
        control_words -= common_words
        
        if not input_words or not control_words:
            return 0.3, f"Management team match inconclusive: {input_team} vs {control_team}"
        
        # Check for significant word overlap
        overlap = input_words & control_words
        if overlap:
            overlap_ratio = len(overlap) / min(len(input_words), len(control_words))
            if overlap_ratio >= 0.5:
                return 0.8, f"Strong management team overlap: {', '.join(overlap)}"
            else:
                return 0.6, f"Partial management team overlap: {', '.join(overlap)}"
        
        # Check for semantic similarity (e.g., "Credit Risk" vs "Credit Operations")
        similar_pairs = [
            (['credit', 'risk'], ['credit', 'ops', 'credit', 'operations']),
            (['fraud', 'operations'], ['fraud', 'strategy', 'fraud', 'ops']),
            (['dispute', 'ops'], ['dispute', 'operations']),
            (['vendor', 'risk'], ['third-party', 'risk']),
            (['compliance'], ['regulatory', 'compliance']),
        ]
        
        for pair1, pair2 in similar_pairs:
            if (any(p in input_words for p in pair1) and any(p in control_words for p in pair2)) or \
               (any(p in input_words for p in pair2) and any(p in control_words for p in pair1)):
                return 0.7, f"Semantically similar management teams: {input_team} vs {control_team}"
        
        return 0.2, f"Management team mismatch: {input_team} vs {control_team}"
    
    def _score_system_match(self, input_attrs: Dict, control_attrs: Dict) -> Tuple[float, str]:
        """
        Score system/application matching (30% weight - INCREASED for accuracy).
        
        System matching is CRITICAL - different systems mean different controls.
        This is now more strict to prevent false positives.
        
        Returns:
            Tuple of (score 0-1.0, explanation string)
        """
        input_systems = input_attrs.get('systems', set())
        control_systems = control_attrs.get('systems', set())
        
        # Filter out common words that might have been incorrectly identified as systems
        # These are NOT systems, just common control language
        # Note: Confluence and Jira ARE systems but are evidence storage, not primary control systems
        # We'll focus on primary control systems for matching
        common_words_not_systems = {
            'daily', 'weekly', 'monthly', 'email', 'process',
            'team', 'management', 'control', 'data', 'system', 'application', 'platform'
        }
        
        # Distinguish between primary control systems and supporting systems
        # Primary systems: Magenta, Prism, MDM Portal, etc. (where the control executes)
        # Supporting systems: Confluence, Jira (evidence storage, not control execution)
        primary_systems = {'magenta', 'prism', 'mdm', 'adminportal', 'launchsync', 
                          'privacysync', 'metr2reporter', 'identity verification platform',
                          'core banking', 'fraud detection system', 'crm', 'servicing system',
                          'sap', 'oracle', 'salesforce', 'servicenow'}
        
        # Filter input systems - keep only primary systems or known systems
        input_systems_filtered = {s for s in input_systems 
                                 if s not in common_words_not_systems and 
                                 (s in primary_systems or len(s) > 4)}  # Known systems or longer names
        
        control_systems_filtered = {s for s in control_systems 
                                   if s not in common_words_not_systems and 
                                   (s in primary_systems or len(s) > 4)}
        
        input_systems = input_systems_filtered
        control_systems = control_systems_filtered
        
        if not input_systems and not control_systems:
            # No systems mentioned in either - this is a problem for production
            # Penalize more heavily as system is critical
            return 0.2, "No specific systems mentioned - system identification is critical for control matching"
        
        if not input_systems or not control_systems:
            # One has systems, other doesn't - STRONG penalty
            # This indicates different control contexts
            found_systems = input_systems or control_systems
            return 0.0, f"System mismatch: One control uses a system ({', '.join(found_systems)}) while the other does not"
        
        # Check for exact matches - STRICT matching required
        matched_systems = input_systems & control_systems
        if matched_systems:
            return 1.0, f"Exact system match: {', '.join(matched_systems)}"
        
        # No system match - this is a critical failure
        # Different systems = different controls (even if language is similar)
        return 0.0, f"CRITICAL: System mismatch. Input uses: {', '.join(input_systems)}, Control uses: {', '.join(control_systems)}. Different systems indicate different controls."
    
    def _score_activity_match(self, input_attrs: Dict, control_attrs: Dict, 
                              input_text: str, control_text: str) -> Tuple[float, str]:
        """
        Score control activity type matching (25% weight).
        
        Uses both extracted attributes and semantic similarity of activity-related terms.
        """
        input_activities = input_attrs.get('activities', set())
        control_activities = control_attrs.get('activities', set())
        
        # Check for exact activity matches
        if input_activities & control_activities:
            matched = input_activities & control_activities
            return 1.0, f"Exact activity match: {', '.join(matched)}"
        
        # If no explicit activities extracted, use semantic similarity on activity-related terms
        if not input_activities and not control_activities:
            # Use TF-IDF similarity on activity-related keywords
            activity_keywords = ['compare', 'reconcile', 'monitor', 'review', 'validate', 
                               'verify', 'test', 'audit', 'identify', 'detect']
            
            input_has_activity = any(kw in input_text.lower() for kw in activity_keywords)
            control_has_activity = any(kw in control_text.lower() for kw in activity_keywords)
            
            if input_has_activity and control_has_activity:
                return 0.7, "Both descriptions contain activity-related terms"
            elif input_has_activity or control_has_activity:
                return 0.3, "Activity terms found in one description only"
            else:
                return 0.5, "No explicit activity patterns detected"
        
        # Partial match - some activities overlap conceptually
        if input_activities or control_activities:
            # Check for semantic similarity (e.g., "compare" vs "reconcile" are similar)
            similar_activities = {
                'comparison': {'reconciliation', 'validation', 'verification'},
                'reconciliation': {'comparison', 'validation'},
                'monitoring': {'review', 'auditing'},
                'review': {'monitoring', 'auditing'},
            }
            
            for input_act in input_activities:
                for control_act in control_activities:
                    if (input_act in similar_activities and control_act in similar_activities[input_act]) or \
                       (control_act in similar_activities and input_act in similar_activities[control_act]):
                        return 0.8, f"Semantically similar activities: {input_act} ≈ {control_act}"
            
            return 0.3, f"Different activity types. Input: {', '.join(input_activities)}, Control: {', '.join(control_activities)}"
        
        return 0.5, "Activity matching inconclusive"
    
    def _score_frequency_match(self, input_attrs: Dict, control_attrs: Dict,
                               control_frequency: str = None) -> Tuple[float, str]:
        """
        Score frequency matching (20% weight).
        
        Checks both extracted frequency from description and explicit frequency field.
        """
        input_freq = input_attrs.get('frequency')
        control_freq = control_attrs.get('frequency') or control_frequency
        
        if not input_freq and not control_freq:
            return 0.5, "No frequency specified in either description"
        
        if input_freq and control_freq:
            if input_freq.lower() == control_freq.lower():
                return 1.0, f"Exact frequency match: {input_freq}"
            else:
                # Check for similar frequencies (e.g., "Daily" vs "daily")
                return 0.0, f"Frequency mismatch. Input: {input_freq}, Control: {control_freq}"
        
        # One has frequency, other doesn't - partial penalty
        return 0.3, f"Frequency specified in one description only. Found: {input_freq or control_freq}"
    
    def _score_trigger_response_match(self, input_attrs: Dict, control_attrs: Dict) -> Tuple[float, str]:
        """
        Score trigger & response pattern matching (20% weight).
        
        Matches error detection, flagging, investigation, and remediation patterns.
        """
        input_triggers = input_attrs.get('triggers', set())
        input_responses = input_attrs.get('responses', set())
        control_triggers = control_attrs.get('triggers', set())
        control_responses = control_attrs.get('responses', set())
        
        # Score trigger matching
        trigger_score = 0.0
        if input_triggers & control_triggers:
            trigger_score = 1.0
            trigger_explanation = f"Trigger match: {', '.join(input_triggers & control_triggers)}"
        elif input_triggers or control_triggers:
            trigger_score = 0.3
            trigger_explanation = "Triggers mentioned in one description only"
        else:
            trigger_score = 0.5
            trigger_explanation = "No explicit trigger patterns"
        
        # Score response matching
        response_score = 0.0
        if input_responses & control_responses:
            response_score = 1.0
            response_explanation = f"Response match: {', '.join(input_responses & control_responses)}"
        elif input_responses or control_responses:
            response_score = 0.3
            response_explanation = "Responses mentioned in one description only"
        else:
            response_score = 0.5
            response_explanation = "No explicit response patterns"
        
        # Combined score (average of trigger and response)
        combined_score = (trigger_score + response_score) / 2.0
        
        explanation = f"{trigger_explanation}. {response_explanation}."
        
        return combined_score, explanation
    
    def _score_evidence_match(self, input_attrs: Dict, control_attrs: Dict) -> Tuple[float, str]:
        """
        Score evidence retention matching (10% weight).
        
        Matches documentation, storage, and evidence retention patterns.
        """
        input_evidence = input_attrs.get('evidence', set())
        control_evidence = control_attrs.get('evidence', set())
        
        if input_evidence & control_evidence:
            matched = input_evidence & control_evidence
            return 1.0, f"Evidence retention match: {', '.join(matched)}"
        
        if input_evidence or control_evidence:
            return 0.4, "Evidence mentioned in one description only"
        
        return 0.5, "No explicit evidence retention patterns"
    
    def _score_control_purpose_match(self, input_attrs: Dict, control_attrs: Dict, 
                                     input_text: str = None, control_text: str = None) -> Tuple[float, str]:
        """
        Score control purpose/objective matching (25% weight - NEW).
        
        This is CRITICAL for functional equivalence. Controls with different purposes
        are different controls, even if they use similar language.
        
        Uses semantic understanding to match related terms (e.g., "income updates" ≈ "income-related data").
        
        Returns:
            Tuple of (score 0-1.0, explanation string)
        """
        input_purpose = input_attrs.get('control_purpose', set())
        control_purpose = control_attrs.get('control_purpose', set())
        
        if not input_purpose and not control_purpose:
            # If no explicit purpose indicators, try semantic matching on key terms
            if input_text and control_text and self.use_semantic_similarity:
                # Semantic synonym groups for key control purposes
                income_terms = ['income', 'income updates', 'income data', 'income-related', 'income accuracy']
                comparison_terms = ['compare', 'compares', 'comparison', 'reconcile', 'reconciliation']
                
                input_lower = input_text.lower()
                control_lower = control_text.lower()
                
                # Check for semantic similarity in key purpose terms
                input_has_income = any(term in input_lower for term in income_terms)
                control_has_income = any(term in control_lower for term in income_terms)
                input_has_compare = any(term in input_lower for term in comparison_terms)
                control_has_compare = any(term in control_lower for term in comparison_terms)
                
                if input_has_income and control_has_income and input_has_compare and control_has_compare:
                    return 0.8, "Semantic match: Both descriptions involve income comparison/reconciliation"
                elif (input_has_income and control_has_income) or (input_has_compare and control_has_compare):
                    return 0.6, "Partial semantic match on key purpose terms"
            
            return 0.5, "No explicit control purpose indicators found"
        
        # Check for exact purpose matches
        matched_purposes = input_purpose & control_purpose
        if matched_purposes:
            return 1.0, f"Exact control purpose match: {', '.join(matched_purposes)}"
        
        # Check for conflicting purposes (e.g., income accuracy vs KYC, data quality vs fraud)
        conflicting_pairs = [
            ({'income_accuracy', 'credit_decision', 'partner_income'}, 
             {'kyc_verification', 'ssn_verification', 'id_verification', 'watchlist_check'}),
            ({'fcra_compliance'}, {'udapp_compliance', 'privacy_compliance'}),
            # CRITICAL: Data quality/fill rate checks are NOT the same as fraud monitoring
            ({'fill_rate_check', 'acquisition_attributes', 'data_quality', 'data_completeness', 'data_anomaly_detection', 'credit_bureau_data'}, 
             {'fraud_monitoring', 'transaction_monitoring', 'fraud_scoring'}),
            # Data quality checks are different from master data management
            ({'fill_rate_check', 'acquisition_attributes', 'data_quality', 'data_completeness'}, 
             {'master_data_management'}),
            # CRITICAL: Data quality/completeness is NOT the same as portfolio performance
            ({'fill_rate_check', 'acquisition_attributes', 'data_quality', 'data_completeness', 'data_anomaly_detection'}, 
             {'default_detection', 'portfolio_performance', 'payment_monitoring', 'pricing_operations', 'portfolio_analytics'}),
            # CRITICAL: Privacy/DNC controls are NOT the same as Identity Verification
            ({'privacy_compliance', 'privacy_optout', 'privacy_registry'}, 
             {'identity_verification', 'identity_validation', 'identity_format_check', 'kyc_verification', 'ssn_verification', 'id_verification'}),
            # CRITICAL: Identity Verification is NOT the same as Privacy
            ({'identity_verification', 'identity_validation', 'identity_format_check', 'ssn_verification', 'id_verification'}, 
             {'privacy_compliance', 'privacy_optout', 'privacy_registry'}),
            # CRITICAL: Data quality is NOT the same as product/pricing operations
            ({'fill_rate_check', 'acquisition_attributes', 'data_quality', 'data_completeness', 'data_anomaly_detection', 'credit_bureau_data'}, 
             {'pricing_operations', 'apr', 'step-up', 'interest calculation', 'rate sync'}),
            # CRITICAL: Authorization expiry/release is NOT the same as authorization blocking
            ({'authorization_expiry', 'funds_availability', 'hold_release'}, 
             {'authorization_blocking', 'fraud_monitoring'}),
            # CRITICAL: Data quality checks are NOT the same as compliance/dispute workflows
            ({'fill_rate_check', 'acquisition_attributes', 'data_quality', 'data_completeness', 'data_anomaly_detection', 'credit_bureau_data'}, 
             {'udapp_compliance', 'fcra_compliance'}),
            # CRITICAL: Transaction processing is NOT the same as authentication/security
            ({'transaction_processing', 'authorization_expiry', 'funds_availability', 'hold_release'}, 
             {'authentication_security', 'fraud_monitoring', 'transaction_monitoring'}),
            # CRITICAL: Authentication/security is NOT the same as transaction processing
            ({'authentication_security'}, 
             {'transaction_processing', 'authorization_expiry', 'funds_availability', 'hold_release', 'transaction_settlement'}),
        ]
        
        for input_set, control_set in conflicting_pairs:
            if (input_purpose & input_set) and (control_purpose & control_set):
                return 0.0, f"CRITICAL: Control purpose mismatch. Input: {', '.join(input_purpose)}, Control: {', '.join(control_purpose)}. Different purposes indicate different controls."
        
        # Partial match or no match
        if input_purpose or control_purpose:
            return 0.2, f"Control purpose mismatch. Input: {', '.join(input_purpose) if input_purpose else 'none'}, Control: {', '.join(control_purpose) if control_purpose else 'none'}"
        
        return 0.5, "Control purpose matching inconclusive"
    
    def _score_control_outcome_match(self, input_attrs: Dict, control_attrs: Dict) -> Tuple[float, str]:
        """
        Score control outcome/action matching (15% weight - NEW).
        
        CRITICAL: Controls with opposite outcomes are different controls.
        Release/Expire ≠ Block/Decline
        Allow ≠ Deny
        
        Returns:
            Tuple of (score 0-1.0, explanation string)
        """
        input_outcomes = input_attrs.get('control_outcome', set())
        control_outcomes = control_attrs.get('control_outcome', set())
        
        if not input_outcomes and not control_outcomes:
            return 0.5, "No explicit control outcome indicators found"
        
        # Check for exact outcome matches
        matched_outcomes = input_outcomes & control_outcomes
        if matched_outcomes:
            return 1.0, f"Exact control outcome match: {', '.join(matched_outcomes)}"
        
        # CRITICAL: Check for conflicting outcomes (opposite actions)
        release_actions = {'action_release', 'action_expire', 'action_allow', 'action_approve', 'action_enable'}
        block_actions = {'action_block', 'action_decline', 'action_deny', 'action_reject', 'action_prevent', 'action_stop'}
        
        input_has_release = bool(input_outcomes & release_actions)
        control_has_release = bool(control_outcomes & release_actions)
        input_has_block = bool(input_outcomes & block_actions)
        control_has_block = bool(control_outcomes & block_actions)
        
        # Hard rejection: Release actions conflict with Block actions
        if (input_has_release and control_has_block) or (input_has_block and control_has_release):
            return 0.0, f"CRITICAL: Control outcome conflict. Input: {', '.join(input_outcomes) if input_outcomes else 'release/allow actions'}, Control: {', '.join(control_outcomes) if control_outcomes else 'block/deny actions'}. Opposite outcomes indicate different controls."
        
        # Partial match: Same type of action (both release or both block, but different specifics)
        if (input_has_release and control_has_release) or (input_has_block and control_has_block):
            return 0.7, f"Partial outcome match: Both involve {'release/allow' if input_has_release else 'block/deny'} actions"
        
        # No match but no conflict
        if input_outcomes or control_outcomes:
            return 0.2, f"Control outcome mismatch. Input: {', '.join(input_outcomes) if input_outcomes else 'none'}, Control: {', '.join(control_outcomes) if control_outcomes else 'none'}"
        
        return 0.5, "Control outcome matching inconclusive"
    
    def _score_risk_domain_match(self, input_attrs: Dict, control_attrs: Dict,
                                 input_risk_category: str = None, control_risk_category: str = None) -> Tuple[float, str]:
        """
        Score risk domain/category matching (15% weight - NEW).
        
        Risk category alignment is important for RCSA and audit traceability.
        
        Returns:
            Tuple of (score 0-1.0, explanation string)
        """
        input_risk_domain = input_attrs.get('risk_domain', set())
        control_risk_domain = control_attrs.get('risk_domain', set())
        
        # Also check explicit risk categories if available
        risk_category_match = False
        if input_risk_category and control_risk_category:
            input_risk_lower = input_risk_category.lower()
            control_risk_lower = control_risk_category.lower()
            
            # Check for exact or partial match
            if input_risk_lower == control_risk_lower:
                risk_category_match = True
            elif any(term in input_risk_lower for term in control_risk_lower.split()) or \
                 any(term in control_risk_lower for term in input_risk_lower.split()):
                risk_category_match = True
        
        # Check risk domain indicators
        matched_domains = input_risk_domain & control_risk_domain
        if matched_domains:
            if risk_category_match:
                return 1.0, f"Exact risk domain match: {', '.join(matched_domains)} (category: {control_risk_category})"
            return 0.8, f"Risk domain match: {', '.join(matched_domains)}"
        
        # Check for conflicting risk domains
        if input_risk_domain and control_risk_domain:
            # Check if they're in completely different domains
            credit_risk_terms = {'credit_risk', 'data_integrity_risk'}
            compliance_risk_terms = {'compliance_risk', 'onboarding_risk', 'privacy_risk'}
            
            input_is_credit = bool(input_risk_domain & credit_risk_terms)
            control_is_credit = bool(control_risk_domain & credit_risk_terms)
            input_is_compliance = bool(input_risk_domain & compliance_risk_terms)
            control_is_compliance = bool(control_risk_domain & compliance_risk_terms)
            
            if (input_is_credit and control_is_compliance) or (input_is_compliance and control_is_credit):
                return 0.0, f"CRITICAL: Risk domain mismatch. Input: {', '.join(input_risk_domain)}, Control: {', '.join(control_risk_domain)}"
        
        if risk_category_match:
            return 0.7, f"Risk category match: {control_risk_category}"
        
        if input_risk_domain or control_risk_domain:
            return 0.3, f"Risk domain mismatch. Input: {', '.join(input_risk_domain) if input_risk_domain else 'none'}, Control: {', '.join(control_risk_domain) if control_risk_domain else 'none'}"
        
        return 0.5, "Risk domain matching inconclusive"
    
    def _score_lifecycle_stage_match(self, input_attrs: Dict, control_attrs: Dict) -> Tuple[float, str]:
        """
        Score lifecycle stage matching (15% weight - NEW).
        
        CRITICAL: Controls at different lifecycle stages are different controls.
        Acquisition/onboarding controls ≠ Post-onboarding/portfolio controls.
        
        Returns:
            Tuple of (score 0-1.0, explanation string)
        """
        input_lifecycle = input_attrs.get('lifecycle_stage', set())
        control_lifecycle = control_attrs.get('lifecycle_stage', set())
        
        if not input_lifecycle and not control_lifecycle:
            return 0.5, "No explicit lifecycle stage indicators found"
        
        # Check for exact lifecycle matches
        matched_lifecycle = input_lifecycle & control_lifecycle
        if matched_lifecycle:
            return 1.0, f"Exact lifecycle stage match: {', '.join(matched_lifecycle)}"
        
        # CRITICAL: Check for conflicting lifecycle stages
        acquisition_stages = {'acquisition_stage', 'early_lifecycle', 'acquisition_data'}
        portfolio_stages = {'post_onboarding', 'portfolio_stage'}
        
        input_is_acquisition = bool(input_lifecycle & acquisition_stages)
        control_is_acquisition = bool(control_lifecycle & acquisition_stages)
        input_is_portfolio = bool(input_lifecycle & portfolio_stages)
        control_is_portfolio = bool(control_lifecycle & portfolio_stages)
        
        # Hard rejection: Acquisition controls ≠ Portfolio controls
        if (input_is_acquisition and control_is_portfolio) or (input_is_portfolio and control_is_acquisition):
            return 0.0, f"CRITICAL: Lifecycle stage mismatch. Input: {', '.join(input_lifecycle) if input_lifecycle else 'acquisition/early'}, Control: {', '.join(control_lifecycle) if control_lifecycle else 'portfolio/post-onboarding'}. Different lifecycle stages indicate different controls."
        
        # Partial match
        if input_lifecycle or control_lifecycle:
            return 0.2, f"Lifecycle stage mismatch. Input: {', '.join(input_lifecycle) if input_lifecycle else 'none'}, Control: {', '.join(control_lifecycle) if control_lifecycle else 'none'}"
        
        return 0.5, "Lifecycle stage matching inconclusive"
    
    def _score_data_domain_match(self, input_attrs: Dict, control_attrs: Dict) -> Tuple[float, str]:
        """
        Score data domain matching (10% weight - NEW).
        
        CRITICAL: Controls operating on different data domains are different controls.
        Application data ≠ Payment data ≠ Portfolio data.
        
        Returns:
            Tuple of (score 0-1.0, explanation string)
        """
        input_domain = input_attrs.get('data_domain', set())
        control_domain = control_attrs.get('data_domain', set())
        
        if not input_domain and not control_domain:
            return 0.5, "No explicit data domain indicators found"
        
        # Check for exact data domain matches
        matched_domain = input_domain & control_domain
        if matched_domain:
            return 1.0, f"Exact data domain match: {', '.join(matched_domain)}"
        
        # CRITICAL: Check for conflicting data domains
        application_data = {'application_data'}
        payment_data = {'payment_data'}
        portfolio_data = {'portfolio_data'}
        
        input_is_application = bool(input_domain & application_data)
        control_is_application = bool(control_domain & application_data)
        input_is_payment = bool(input_domain & payment_data)
        control_is_payment = bool(control_domain & payment_data)
        input_is_portfolio = bool(input_domain & portfolio_data)
        control_is_portfolio = bool(control_domain & portfolio_data)
        
        # Hard rejection: Application data controls ≠ Payment/Portfolio data controls
        if (input_is_application and (control_is_payment or control_is_portfolio)) or \
           ((input_is_payment or input_is_portfolio) and control_is_application):
            return 0.0, f"CRITICAL: Data domain mismatch. Input: {', '.join(input_domain) if input_domain else 'application'}, Control: {', '.join(control_domain) if control_domain else 'payment/portfolio'}. Different data domains indicate different controls."
        
        if input_domain or control_domain:
            return 0.2, f"Data domain mismatch. Input: {', '.join(input_domain) if input_domain else 'none'}, Control: {', '.join(control_domain) if control_domain else 'none'}"
        
        return 0.5, "Data domain matching inconclusive"
    
    def _calculate_weighted_score(self, dimension_scores: Dict[str, float]) -> float:
        """
        Calculate final weighted similarity score with updated weights.
        
        New formula prioritizes functional equivalence:
        Total = 0.30*ControlPurpose + 0.20*System + 0.15*ControlOutcome + 0.15*LifecycleStage + 
                0.10*DataDomain + 0.05*Activity + 0.03*RiskDomain + 0.02*Frequency
        """
        total = (
            dimension_scores.get('control_purpose', 0.0) * self.WEIGHT_CONTROL_PURPOSE +
            dimension_scores.get('system', 0.0) * self.WEIGHT_SYSTEM +
            dimension_scores.get('control_outcome', 0.0) * self.WEIGHT_CONTROL_OUTCOME +
            dimension_scores.get('lifecycle_stage', 0.0) * self.WEIGHT_LIFECYCLE_STAGE +
            dimension_scores.get('data_domain', 0.0) * self.WEIGHT_DATA_DOMAIN +
            dimension_scores.get('activity', 0.0) * self.WEIGHT_ACTIVITY +
            dimension_scores.get('risk_domain', 0.0) * self.WEIGHT_RISK_DOMAIN +
            dimension_scores.get('frequency', 0.0) * self.WEIGHT_FREQUENCY +
            dimension_scores.get('trigger_response', 0.0) * self.WEIGHT_TRIGGER_RESPONSE +
            dimension_scores.get('evidence', 0.0) * self.WEIGHT_EVIDENCE
        )
        
        return round(total, 4)
    
    def _build_match_info_dict(self, match_data: Dict, row: pd.Series, confidence_tier: str, confidence_label: str, include_full_dimensions: bool = True) -> Dict:
        """
        Build match information dictionary from match data.
        Centralized method to avoid code duplication.
        
        Args:
            match_data: Match data dictionary with scores and explanations
            row: DataFrame row with control information
            confidence_tier: Confidence tier (HIGH, REVIEW, LOW, VERY_LOW)
            confidence_label: Human-readable confidence label
            include_full_dimensions: Whether to include full dimension score details
            
        Returns:
            Dictionary with match information
        """
        final_score = match_data['final_score']
        dimension_scores = match_data['dimension_scores']
        explanations = match_data['explanations']
        
        # Build base match info
        match_info = {
            'control_id': str(row.get('control_id', '')),
            'control_name': str(row.get('control_name', '')),
            'description': str(row.get('control_description', '')),
            'similarity_score': float(final_score),
            'match_percentage': f"{final_score * 100:.2f}%",
            'confidence_tier': confidence_tier,
            'confidence_label': confidence_label,
            'control_record_id': match_data['control_record_id'],
            'product': str(row.get('product', '')),
            'risk_category': str(row.get('risk_category', '')),
            'control_owner': str(row.get('control_owner', '')),
            'control_type': str(row.get('control_type', '')),
            'frequency': str(row.get('frequency', '')),
            'weighted_score': float(match_data['weighted_score']),
            'base_similarity': float(match_data['base_score']),
            'match_explanation': self._generate_match_explanation(match_data),
        }
        
        # Add dimension scores (full details or simplified)
        if include_full_dimensions:
            match_info['dimension_scores'] = {
                'system': {
                    'score': float(dimension_scores.get('system', 0.0)),
                    'weight': self.WEIGHT_SYSTEM,
                    'weighted_contribution': float(dimension_scores.get('system', 0.0) * self.WEIGHT_SYSTEM),
                    'explanation': explanations.get('system', ''),
                },
                'control_purpose': {
                    'score': float(dimension_scores.get('control_purpose', 0.0)),
                    'weight': self.WEIGHT_CONTROL_PURPOSE,
                    'weighted_contribution': float(dimension_scores.get('control_purpose', 0.0) * self.WEIGHT_CONTROL_PURPOSE),
                    'explanation': explanations.get('control_purpose', ''),
                },
                'control_outcome': {
                    'score': float(dimension_scores.get('control_outcome', 0.0)),
                    'weight': self.WEIGHT_CONTROL_OUTCOME,
                    'weighted_contribution': float(dimension_scores.get('control_outcome', 0.0) * self.WEIGHT_CONTROL_OUTCOME),
                    'explanation': explanations.get('control_outcome', ''),
                },
                'lifecycle_stage': {
                    'score': float(dimension_scores.get('lifecycle_stage', 0.0)),
                    'weight': self.WEIGHT_LIFECYCLE_STAGE,
                    'weighted_contribution': float(dimension_scores.get('lifecycle_stage', 0.0) * self.WEIGHT_LIFECYCLE_STAGE),
                    'explanation': explanations.get('lifecycle_stage', ''),
                },
                'data_domain': {
                    'score': float(dimension_scores.get('data_domain', 0.0)),
                    'weight': self.WEIGHT_DATA_DOMAIN,
                    'weighted_contribution': float(dimension_scores.get('data_domain', 0.0) * self.WEIGHT_DATA_DOMAIN),
                    'explanation': explanations.get('data_domain', ''),
                },
                'activity': {
                    'score': float(dimension_scores.get('activity', 0.0)),
                    'weight': self.WEIGHT_ACTIVITY,
                    'weighted_contribution': float(dimension_scores.get('activity', 0.0) * self.WEIGHT_ACTIVITY),
                    'explanation': explanations.get('activity', ''),
                },
                'risk_domain': {
                    'score': float(dimension_scores.get('risk_domain', 0.0)),
                    'weight': self.WEIGHT_RISK_DOMAIN,
                    'weighted_contribution': float(dimension_scores.get('risk_domain', 0.0) * self.WEIGHT_RISK_DOMAIN),
                    'explanation': explanations.get('risk_domain', ''),
                },
                'frequency': {
                    'score': float(dimension_scores.get('frequency', 0.0)),
                    'weight': self.WEIGHT_FREQUENCY,
                    'weighted_contribution': float(dimension_scores.get('frequency', 0.0) * self.WEIGHT_FREQUENCY),
                    'explanation': explanations.get('frequency', ''),
                },
                'trigger_response': {
                    'score': float(dimension_scores.get('trigger_response', 0.0)),
                    'weight': self.WEIGHT_TRIGGER_RESPONSE,
                    'weighted_contribution': float(dimension_scores.get('trigger_response', 0.0) * self.WEIGHT_TRIGGER_RESPONSE),
                    'explanation': explanations.get('trigger_response', ''),
                },
                'evidence': {
                    'score': float(dimension_scores.get('evidence', 0.0)),
                    'weight': self.WEIGHT_EVIDENCE,
                    'weighted_contribution': float(dimension_scores.get('evidence', 0.0) * self.WEIGHT_EVIDENCE),
                    'explanation': explanations.get('evidence', ''),
                },
                'management_team': {
                    'score': float(dimension_scores.get('management_team', 0.0)),
                    'weight': 0.0,
                    'weighted_contribution': 0.0,
                    'explanation': explanations.get('management_team', ''),
                },
            }
        else:
            # Simplified dimension scores for additional matches
            match_info['dimension_scores'] = {
                'system': {'score': float(dimension_scores.get('system', 0.0))},
                'control_purpose': {'score': float(dimension_scores.get('control_purpose', 0.0))},
                'control_outcome': {'score': float(dimension_scores.get('control_outcome', 0.0))},
                'lifecycle_stage': {'score': float(dimension_scores.get('lifecycle_stage', 0.0))},
                'data_domain': {'score': float(dimension_scores.get('data_domain', 0.0))},
            }
        
        return match_info
    
    def find_best_match(self, input_description: str, top_n: int = 3) -> List[Dict]:
        """
        Find best matching controls using enhanced multi-dimensional weighted matching.
        
        This method:
        1. Checks for exact matches first (100% score for identical descriptions)
        2. Extracts structured attributes from input description
        3. Calculates base semantic similarity (TF-IDF cosine)
        4. Scores each dimension separately for all controls
        5. Combines scores using weighted formula
        6. Returns top matches with detailed explanations
        
        Args:
            input_description: The control description to match
            top_n: Number of top matches to return
            
        Returns:
            List of dictionaries containing match details with dimension breakdowns
        """
        if self.vectorized_controls is None:
            raise ValueError("Similarity index not built. Call build_similarity_index() first.")
        
        # Clean input description
        clean_input = self._clean_text(input_description)
        
        if len(clean_input) < 10:
            return []
        
        # Extract attributes from input description
        input_attributes = self._extract_attributes(input_description)
        
        # CRITICAL: Classify control domain (Privacy, Identity Verification, Data Quality, etc.)
        input_domain = self._classify_control_domain(input_description)
        if self.enable_logging:
            logger.debug(f"Input control domain classified as: {input_domain}")
        
        # Get valid control data first
        valid_mask = self.control_data['control_description_clean'].str.len() > 10
        valid_data = self.control_data[valid_mask].copy()
        valid_indices = valid_data.index.tolist()
        
        # Pre-classify all controls by domain (for filtering)
        if 'control_domain' not in valid_data.columns:
            if self.enable_logging:
                logger.debug("Classifying all controls by domain...")
            valid_data['control_domain'] = valid_data['control_description'].apply(self._classify_control_domain)
            if self.enable_logging:
                logger.debug(f"Domain distribution: {dict(valid_data['control_domain'].value_counts())}")
        
        # Calculate semantic similarity using multiple methods
        # Method 1: TF-IDF (baseline - always used)
        input_vector = self.base_vectorizer.transform([clean_input])
        tfidf_similarities = cosine_similarity(input_vector, self.vectorized_controls)[0]
        
        # Method 2: Semantic embeddings (like ChatGPT uses) - if available
        # Uses shared model instance (loaded once at server startup)
        semantic_similarities = None
        semantic_used = False
        
        if self.use_semantic_similarity and self.semantic_embeddings is not None and self.semantic_model:
            try:
                if self.enable_logging:
                    logger.debug("Calculating semantic similarity using shared sentence transformer model")
                
                # Generate semantic embedding for input description
                # Use original description for better semantic understanding
                # Uses the shared model instance (no reload needed)
                input_embedding = self.semantic_model.encode(
                    [input_description],
                    convert_to_numpy=True,
                    show_progress_bar=False
                )[0]
                
                # Calculate cosine similarity with all control embeddings
                # This captures semantic meaning, not just keywords (like ChatGPT)
                semantic_similarities = cosine_similarity(
                    input_embedding.reshape(1, -1),
                    self.semantic_embeddings
                )[0]
                
                semantic_used = True
                if self.enable_logging:
                    max_semantic = float(np.max(semantic_similarities))
                    logger.debug(f"Semantic similarity calculated. Max: {max_semantic:.3f}")
            except Exception as e:
                if self.enable_logging:
                    logger.warning(f"Error calculating semantic similarity: {str(e)}")
                semantic_similarities = None
        
        # Combine TF-IDF and semantic similarities (weighted average)
        # Semantic similarity is more accurate for meaning, TF-IDF is good for exact matches
        if semantic_similarities is not None:
            # Use 70% semantic + 30% TF-IDF for better semantic understanding (like ChatGPT)
            base_similarities = (0.7 * semantic_similarities) + (0.3 * tfidf_similarities)
            if self.enable_logging:
                logger.debug("Using hybrid similarity: 70% semantic + 30% TF-IDF")
        else:
            # Fallback to TF-IDF only
            base_similarities = tfidf_similarities
            if self.enable_logging:
                logger.debug("Using TF-IDF only (semantic embeddings not available)")
        
        # For exact text matches, ensure we get 1.0 similarity
        # This handles cases where similarity might give slightly less than 1.0
        for idx, (data_idx, row) in enumerate(valid_data.iterrows()):
            control_desc_clean = row.get('control_description_clean', '')
            if clean_input == control_desc_clean:
                base_similarities[idx] = 1.0
        
        # Calculate enhanced scores for all controls
        enhanced_scores = []
        
        for idx, (data_idx, row) in enumerate(valid_data.iterrows()):
            # Get base similarity score
            base_score = float(base_similarities[idx])
            
            # Skip if base similarity is too low (optimization)
            if base_score < 0.05:
                continue
            
            # CRITICAL: Domain mismatch hard rejection
            # If domains don't match, this is a false positive regardless of similarity
            control_domain = row.get('control_domain', 'unknown')
            if input_domain != 'unknown' and control_domain != 'unknown':
                if input_domain != control_domain:
                    # Hard reject: Different domains = different controls
                    # Privacy ≠ Identity Verification ≠ Data Quality ≠ Fraud
                    if self.enable_logging and idx < 3:
                        logger.debug(f"DOMAIN MISMATCH REJECTED: Input={input_domain}, Control={control_domain}")
                    continue  # Skip this control entirely
            
            # Additional check: Even if one is 'unknown', check for exclusion terms
            if input_domain != 'unknown':
                domain_config = self.control_domains.get(input_domain, {})
                exclude_terms = domain_config.get('exclude', [])
                control_desc_lower = row.get('control_description', '').lower()
                
                # If control description contains exclusion terms for input domain, reject
                if any(exclude_term in control_desc_lower for exclude_term in exclude_terms):
                    if self.enable_logging and idx < 3:
                        logger.debug(f"EXCLUSION TERM DETECTED: Control contains terms incompatible with {input_domain}")
                    continue
            
            # CRITICAL: Entity-based exclusion (NER) - Check early before expensive scoring
            # Extract control attributes once for entity checking
            control_attributes_early = row.get('extracted_attributes', {})
            if not control_attributes_early:
                control_attributes_early = self._extract_attributes(row.get('control_description', ''))
            
            input_entities = input_attributes.get('domain_entities', set())
            control_entities = control_attributes_early.get('domain_entities', set())
            
            # Extract entity types (transaction_entities, authentication_entities, etc.)
            input_entity_types = {e.split(':')[0] for e in input_entities if ':' in e}
            control_entity_types = {e.split(':')[0] for e in control_entities if ':' in e}
            
            # Hard exclusion: If entity types conflict (transaction vs authentication, etc.)
            if input_entity_types and control_entity_types:
                conflicting_entity_pairs = [
                    ({'transaction_entities'}, {'authentication_entities'}),
                    ({'transaction_entities'}, {'fraud_entities'}),
                    ({'authentication_entities'}, {'transaction_entities'}),
                    ({'authentication_entities'}, {'data_quality_entities'}),
                ]
                
                for input_types, control_types in conflicting_entity_pairs:
                    if (input_entity_types & input_types) and (control_entity_types & control_types):
                        if self.enable_logging and idx < 3:
                            logger.debug(f"ENTITY TYPE CONFLICT: Input has {input_types}, Control has {control_types}")
                        continue  # Hard exclude - go to next control
                
            # Check for exact or near-exact match first (handles identical descriptions)
            control_desc_clean = row.get('control_description_clean', '')
            
            # Exact match detection: if cleaned texts are identical, this is a perfect match
            if clean_input == control_desc_clean:
                # Perfect match - all dimensions should be 1.0
                final_score = 1.0
                weighted_score = 1.0
                base_score = 1.0
                
                dimension_scores = {
                    'system': 1.0,
                    'control_purpose': 1.0,
                    'control_outcome': 1.0,
                    'lifecycle_stage': 1.0,
                    'data_domain': 1.0,
                    'activity': 1.0,
                    'risk_domain': 1.0,
                    'frequency': 1.0,
                    'trigger_response': 1.0,
                    'evidence': 1.0,
                    'management_team': 1.0,  # Exact match - identical descriptions
                }
                
                explanations = {
                    'system': "Exact match - identical control descriptions",
                    'control_purpose': "Exact match - identical control descriptions",
                    'control_outcome': "Exact match - identical control descriptions",
                    'lifecycle_stage': "Exact match - identical control descriptions",
                    'data_domain': "Exact match - identical control descriptions",
                    'activity': "Exact match - identical control descriptions",
                    'risk_domain': "Exact match - identical control descriptions",
                    'frequency': "Exact match - identical control descriptions",
                    'trigger_response': "Exact match - identical control descriptions",
                    'evidence': "Exact match - identical control descriptions",
                    'management_team': "Exact match - identical control descriptions",
                }
            else:
                # Use already extracted control attributes (extracted earlier for entity check)
                control_attributes = control_attributes_early
                
                control_description = row.get('control_description', '')
                control_frequency = row.get('frequency', '')
                control_risk_category = row.get('risk_category', '')
                
                # Score each dimension (prioritizing functional equivalence)
                system_score, system_explanation = self._score_system_match(
                    input_attributes, control_attributes
                )
                
                # NEW: Control purpose matching (critical for functional equivalence)
                # Pass text for semantic matching (like ChatGPT)
                control_purpose_score, control_purpose_explanation = self._score_control_purpose_match(
                    input_attributes, control_attributes,
                    input_description, control_description
                )
                
                # CRITICAL: Hard exclusion if control purpose conflicts (score = 0.0)
                if control_purpose_score == 0.0:
                    if self.enable_logging and idx < 3:
                        logger.debug(f"HARD EXCLUSION: Control purpose conflict - {control_purpose_explanation}")
                    continue  # Skip this control entirely
                
                # NEW: Control outcome/action matching (CRITICAL - distinguishes release vs block)
                control_outcome_score, control_outcome_explanation = self._score_control_outcome_match(
                    input_attributes, control_attributes
                )
                
                # CRITICAL: Hard exclusion if control outcomes conflict (score = 0.0)
                if control_outcome_score == 0.0:
                    if self.enable_logging and idx < 3:
                        logger.debug(f"HARD EXCLUSION: Control outcome conflict - {control_outcome_explanation}")
                    continue  # Skip this control entirely
                
                activity_score, activity_explanation = self._score_activity_match(
                    input_attributes, control_attributes,
                    clean_input, control_desc_clean
                )
                
                # NEW: Lifecycle stage matching (CRITICAL)
                lifecycle_score, lifecycle_explanation = self._score_lifecycle_stage_match(
                    input_attributes, control_attributes
                )
                
                # CRITICAL: Hard exclusion if lifecycle stages conflict (score = 0.0)
                if lifecycle_score == 0.0:
                    if self.enable_logging and idx < 3:
                        logger.debug(f"HARD EXCLUSION: Lifecycle stage conflict - {lifecycle_explanation}")
                    continue  # Skip this control entirely
                
                # NEW: Data domain matching (CRITICAL)
                data_domain_score, data_domain_explanation = self._score_data_domain_match(
                    input_attributes, control_attributes
                )
                
                # CRITICAL: Hard exclusion if data domains conflict (score = 0.0)
                if data_domain_score == 0.0:
                    if self.enable_logging and idx < 3:
                        logger.debug(f"HARD EXCLUSION: Data domain conflict - {data_domain_explanation}")
                    continue  # Skip this control entirely
                
                # Risk domain matching
                # CRITICAL: Use control record's risk category from database (this is available)
                # Input risk category would need to be provided separately, so we pass None
                # The risk domain matching will use the extracted risk_domain attributes AND control_risk_category
                input_risk_category = None  # Not available from description alone
                
                # CRITICAL: Enhanced risk taxonomy gate
                # Check explicit risk category from control record first (strong signal)
                if control_risk_category:
                    control_risk_lower = control_risk_category.lower()
                    # Hard exclusion: Transaction Fraud risk category should NOT match Transaction Processing lifecycle
                    # Transaction Fraud = fraud/authentication risk
                    # Transaction Processing = operational/authorization lifecycle risk
                    risk_conflicts = [
                        ('transaction fraud', ['transaction processing', 'authorization lifecycle', 'transaction processing rules']),
                        ('authentication', ['transaction processing', 'authorization lifecycle']),
                        ('fraud', ['transaction processing', 'authorization lifecycle']),
                        ('security', ['transaction processing', 'authorization lifecycle']),
                    ]
                    
                    for risk_term, exclude_terms in risk_conflicts:
                        if risk_term in control_risk_lower:
                            desc_lower = input_description.lower()
                            if any(ex_term in desc_lower for ex_term in exclude_terms):
                                if self.enable_logging and idx < 3:
                                    logger.debug(f"HARD EXCLUSION: Risk category '{control_risk_category}' conflicts with transaction processing lifecycle")
                                continue
                
                risk_domain_score, risk_domain_explanation = self._score_risk_domain_match(
                    input_attributes, control_attributes,
                    input_risk_category, control_risk_category
                )
                
                # CRITICAL: Hard exclusion if risk domains conflict (score = 0.0)
                if risk_domain_score == 0.0:
                    if self.enable_logging and idx < 3:
                        logger.debug(f"HARD EXCLUSION: Risk domain conflict - {risk_domain_explanation}")
                    continue  # Skip this control entirely
                
                # Additional hard exclusion: Low similarity + risk domain mismatch
                if base_score < 0.50 and risk_domain_score < 0.50:
                    if self.enable_logging and idx < 3:
                        logger.debug(f"HARD EXCLUSION: Low similarity ({base_score:.2f}) + risk domain mismatch")
                    continue
                
                frequency_score, frequency_explanation = self._score_frequency_match(
                    input_attributes, control_attributes, control_frequency
                )
                
                trigger_response_score, trigger_response_explanation = self._score_trigger_response_match(
                    input_attributes, control_attributes
                )
                
                evidence_score, evidence_explanation = self._score_evidence_match(
                    input_attributes, control_attributes
                )
                
                # NEW: Management team matching (supporting signal - enhances confidence)
                management_team_score, management_team_explanation = self._score_management_team_match(
                    input_attributes, control_attributes
                )
                
                # Calculate weighted score with new dimensions
                dimension_scores = {
                    'system': system_score,
                    'control_purpose': control_purpose_score,
                    'control_outcome': control_outcome_score,  # NEW - control action/outcome
                    'lifecycle_stage': lifecycle_score,  # NEW
                    'data_domain': data_domain_score,    # NEW
                    'activity': activity_score,
                    'risk_domain': risk_domain_score,
                    'frequency': frequency_score,
                    'trigger_response': trigger_response_score,
                    'evidence': evidence_score,
                    'management_team': management_team_score,  # NEW - supporting signal
                }
                
                weighted_score = self._calculate_weighted_score(dimension_scores)
                
                # BONUS: If management teams match, boost confidence (same team = higher confidence in match)
                if management_team_score >= 0.8:
                    weighted_score = min(1.0, weighted_score * 1.05)  # 5% bonus for strong management team match
                elif management_team_score >= 0.6:
                    weighted_score = min(1.0, weighted_score * 1.02)  # 2% bonus for partial match
                
                explanations = {
                    'system': system_explanation,
                    'control_purpose': control_purpose_explanation,
                    'control_outcome': control_outcome_explanation,  # NEW - control action/outcome
                    'lifecycle_stage': lifecycle_explanation,  # NEW
                    'data_domain': data_domain_explanation,    # NEW
                    'activity': activity_explanation,
                    'risk_domain': risk_domain_explanation,
                    'frequency': frequency_explanation,
                    'trigger_response': trigger_response_explanation,
                    'evidence': evidence_explanation,
                    'management_team': management_team_explanation,  # NEW - supporting signal
                }
                
                # Apply penalties for critical dimension mismatches
                # System and control purpose are CRITICAL - mismatches should heavily penalize
                penalty = 1.0
                
                # Critical penalty: System mismatch (different systems = different controls)
                if system_score == 0.0:
                    penalty *= 0.2  # 80% penalty for system mismatch (STRONGER)
                    if self.enable_logging:
                        logger.debug(f"System mismatch penalty applied: {system_explanation}")
                
                # Critical penalty: Control purpose mismatch (different purposes = different controls)
                if control_purpose_score == 0.0:
                    penalty *= 0.3  # 70% penalty for purpose mismatch (STRONGER)
                    if self.enable_logging:
                        logger.debug(f"Control purpose mismatch penalty applied: {control_purpose_explanation}")
                
                # CRITICAL penalty: Lifecycle stage mismatch (acquisition ≠ portfolio)
                if lifecycle_score == 0.0:
                    penalty *= 0.2  # 80% penalty for lifecycle mismatch (STRONGER)
                    if self.enable_logging:
                        logger.debug(f"Lifecycle stage mismatch penalty applied: {lifecycle_explanation}")
                
                # CRITICAL penalty: Data domain mismatch (application ≠ payment/portfolio)
                if data_domain_score == 0.0:
                    penalty *= 0.3  # 70% penalty for data domain mismatch (STRONGER)
                    if self.enable_logging:
                        logger.debug(f"Data domain mismatch penalty applied: {data_domain_explanation}")
                
                # Apply penalty to weighted score
                penalized_weighted_score = weighted_score * penalty
                
                # HARD REJECTION RULES: If critical dimensions mismatch, reject regardless of base similarity
                # This prevents false positives from generic language matches
                critical_mismatches = []
                if system_score == 0.0:
                    critical_mismatches.append("System")
                if control_purpose_score == 0.0:
                    critical_mismatches.append("Control Purpose")
                if lifecycle_score == 0.0:
                    critical_mismatches.append("Lifecycle Stage")
                if data_domain_score == 0.0:
                    critical_mismatches.append("Data Domain")
                
                # If 2+ critical mismatches, hard reject (score < 30%)
                if len(critical_mismatches) >= 2:
                    final_score = min(0.30, penalized_weighted_score * 0.3)
                    if idx < 3:
                        print(f"   🚫 HARD REJECTION: {len(critical_mismatches)} critical mismatches ({', '.join(critical_mismatches)})")
                # If 1 critical mismatch, heavily penalize
                elif len(critical_mismatches) == 1:
                    final_score = min(0.50, penalized_weighted_score * 0.5)
                    if idx < 3:
                        print(f"   ⚠️ HEAVY PENALTY: Critical mismatch in {critical_mismatches[0]}")
                # PRIORITIZE STRUCTURED MATCHING - base similarity should not override critical mismatches
                elif base_score > 0.95 and system_score > 0.0 and control_purpose_score > 0.0 and lifecycle_score > 0.0 and data_domain_score > 0.0:
                    # High semantic similarity with matching critical dimensions
                    final_score = min(1.0, (base_score * 0.05) + (penalized_weighted_score * 0.95) + 0.05)
                    if idx < 3:
                        print(f"   ✅ All critical dimensions match - Final: {final_score:.3f}")
                else:
                    # Combine base similarity (5%) with penalized weighted score (95%)
                    # HEAVILY prioritize structured matching over base similarity
                    final_score = (base_score * 0.05) + (penalized_weighted_score * 0.95)
                    if idx < 3:
                        print(f"   Final score (5% base + 95% structured): {final_score:.3f}")
                
                # Ensure final score doesn't exceed penalized weighted score (prevent false positives)
                final_score = min(final_score, penalized_weighted_score * 1.02)
            
            # Get control record ID if available
            control_record_id = row.get('id', None)
            if control_record_id is not None:
                if isinstance(control_record_id, (np.integer, np.int64)):
                    control_record_id = int(control_record_id)
            
            enhanced_scores.append({
                'data_idx': data_idx,
                'row': row,
                'final_score': final_score,
                'weighted_score': weighted_score,
                'base_score': base_score,
                'dimension_scores': dimension_scores,
                'explanations': explanations,
                'control_record_id': control_record_id,
                'is_exact_match': (clean_input == control_desc_clean),
            })
        
        # Sort by final score (descending)
        enhanced_scores.sort(key=lambda x: x['final_score'], reverse=True)
        
        # Get top N matches (ensure we get at least top 3 if available above threshold)
        # Request more candidates to ensure we can return top 3 even after filtering
        candidate_count = max(top_n * 2, 10)  # Get 2x candidates to ensure we have enough after filtering
        top_matches = enhanced_scores[:candidate_count]
        
        # Log summary (only if logging enabled)
        if self.enable_logging:
            logger.info(f"Matching Summary: {len(enhanced_scores)} controls analyzed, {len(top_matches)} matches found")
            if top_matches:
                best_match = top_matches[0]
                logger.info(f"Best match score: {best_match['final_score']:.3f} ({best_match['final_score']*100:.1f}%)")
                logger.debug(f"Best match - System: {best_match['dimension_scores'].get('system', 0):.2f}, "
                           f"Purpose: {best_match['dimension_scores'].get('control_purpose', 0):.2f}, "
                           f"Outcome: {best_match['dimension_scores'].get('control_outcome', 0):.2f}, "
                           f"Lifecycle: {best_match['dimension_scores'].get('lifecycle_stage', 0):.2f}, "
                           f"Data Domain: {best_match['dimension_scores'].get('data_domain', 0):.2f}")
        
        # CONFIDENCE TIER FILTERING (intelligent matching)
        # >=85%: Lock match (high confidence)
        # 60-85%: Analyst review (moderate confidence)
        # 20-60%: Low confidence (still return for analyst review)
        # <20%: Auto-reject (very low confidence - likely false positives)
        CONFIDENCE_TIER_HIGH = 0.85   # Lock match
        CONFIDENCE_TIER_REVIEW = 0.60  # Analyst review
        CONFIDENCE_TIER_LOW = 0.20    # Minimum acceptable similarity (20-30% range)
        CONFIDENCE_TIER_REJECT = 0.20  # Auto-reject below this (only if ALL matches are below)
        
        # RANK 2 IMPROVEMENT: Stricter requirements when Rank 1 is perfect
        # But allow lower scores if we need to return top 3 matches
        RANK2_MIN_SIMILARITY = 0.20  # Lowered to allow more matches (was 0.70)
        RANK2_MIN_PURPOSE_SCORE = 0.3  # Lowered threshold (was 0.5)
        
        matches = []
        
        # Check if Rank 1 is an exact/perfect match
        rank1_is_perfect = False
        rank1_domain = None
        rank1_purpose = None
        rank1_risk_category = None
        
        if top_matches and len(top_matches) > 0:
            rank1 = top_matches[0]
            rank1_is_perfect = (rank1['final_score'] >= 0.95 or rank1.get('is_exact_match', False))
            
            if rank1_is_perfect:
                # Extract Rank 1 attributes for filtering Rank 2
                rank1_row = rank1['row']
                rank1_attrs = rank1_row.get('extracted_attributes', {})
                if isinstance(rank1_attrs, dict):
                    rank1_purpose = rank1_attrs.get('control_purpose', set())
                    rank1_domain = self._classify_control_domain(rank1_row.get('control_description', ''))
                rank1_risk_category = rank1_row.get('risk_category', '')
        
        # Intelligent matching: Return at least top 3 matches if they exist above minimum threshold
        # Only reject if ALL matches are below 20-30% similarity
        matches = []
        min_acceptable_score = CONFIDENCE_TIER_REJECT  # 20% minimum
        
        for idx, match_data in enumerate(top_matches):
            final_score = match_data['final_score']
            
            # Only reject if score is below absolute minimum (20%)
            # This allows matches down to 20-30% to be returned for analyst review
            if final_score < min_acceptable_score:
                if self.enable_logging:
                    logger.debug(f"Rejected match with score {final_score:.2%} (below {min_acceptable_score:.0%} absolute minimum)")
                continue
            
            # For Rank 2+ when Rank 1 is perfect, apply intelligent filtering
            # But be more lenient to ensure we return top 3 matches
            if idx >= 1 and rank1_is_perfect:  # Rank 2 or lower
                # Only apply stricter filtering if we already have good matches
                # If we need to fill top 3, be more lenient
                if len(matches) >= 2:
                    # We already have 2 good matches, can be stricter for rank 3
                    if final_score < 0.30:  # 30% minimum for rank 3 when rank 1 is perfect
                        if self.enable_logging:
                            logger.debug(f"Rank {idx+1} rejected: Score {final_score:.2%} below 30% (Rank 1 is perfect and we have 2 matches)")
                        continue
                else:
                    # We need more matches, be more lenient
                    if final_score < RANK2_MIN_SIMILARITY:
                        if self.enable_logging:
                            logger.debug(f"Rank {idx+1} rejected: Score {final_score:.2%} below minimum {RANK2_MIN_SIMILARITY:.0%}")
                        continue
                
                # Purpose alignment check - more lenient
                purpose_score = match_data['dimension_scores'].get('control_purpose', 0.0)
                if purpose_score < RANK2_MIN_PURPOSE_SCORE and len(matches) >= 2:
                    # Only reject on purpose if we already have 2 matches
                    if self.enable_logging:
                        logger.debug(f"Rank {idx+1} rejected: Purpose score {purpose_score:.2f} below minimum {RANK2_MIN_PURPOSE_SCORE:.2f}")
                    continue
                
                # Domain/purpose alignment - more lenient when we need matches
                row = match_data['row']
                rank2_domain = self._classify_control_domain(row.get('control_description', ''))
                rank2_attrs = row.get('extracted_attributes', {})
                rank2_purpose = set()
                if isinstance(rank2_attrs, dict):
                    rank2_purpose = rank2_attrs.get('control_purpose', set())
                
                # Check domain/purpose alignment
                domain_match = (rank2_domain == rank1_domain and rank1_domain != 'unknown')
                purpose_match = bool(rank1_purpose and rank2_purpose and rank1_purpose.intersection(rank2_purpose))
                
                # Only reject on domain/purpose mismatch if we already have 2+ matches
                if not domain_match and not purpose_match and len(matches) >= 2:
                    if self.enable_logging:
                        logger.debug(f"Rank {idx+1} rejected: No domain/purpose alignment (Rank 1 domain: {rank1_domain}, Rank 2 domain: {rank2_domain})")
                    continue
                
                # Risk category check - only if we have enough matches
                rank2_risk_category = row.get('risk_category', '')
                if rank1_risk_category and rank2_risk_category and len(matches) >= 2:
                    if not domain_match and not purpose_match and rank1_risk_category != rank2_risk_category:
                        if self.enable_logging:
                            logger.debug(f"Rank {idx+1} rejected: Risk category mismatch (Rank 1: {rank1_risk_category}, Rank 2: {rank2_risk_category})")
                        continue
            
            # Continue with match processing (only if not rejected above)
            row = match_data['row']
            
            # Determine confidence tier (updated for lower thresholds)
            final_score = match_data['final_score']
            if final_score >= CONFIDENCE_TIER_HIGH:
                confidence_tier = 'HIGH'
                confidence_label = 'Lock Match'
            elif final_score >= CONFIDENCE_TIER_REVIEW:
                confidence_tier = 'REVIEW'
                confidence_label = 'Analyst Review'
            elif final_score >= CONFIDENCE_TIER_LOW:
                confidence_tier = 'LOW'
                confidence_label = 'Low Confidence - Analyst Review Recommended'
            else:
                confidence_tier = 'VERY_LOW'
                confidence_label = 'Very Low Confidence - Manual Review Required'
            
            # Build detailed match information using centralized method
            match_info = self._build_match_info_dict(
                match_data, row, confidence_tier, confidence_label, include_full_dimensions=True
            )
            
            matches.append(match_info)
        
        # Intelligent matching: Ensure we return at least top 3 matches if they exist above minimum threshold
        # Only return empty if ALL potential matches are below 20% similarity
        if len(matches) < top_n and len(enhanced_scores) > len(matches):
            # Track which matches we've already added (by data_idx)
            added_indices = {match_data['data_idx'] for match_data in top_matches[:len(matches)]}
            
            # Try to get more matches to reach top_n (at least 3)
            for match_data in enhanced_scores:
                if len(matches) >= top_n:
                    break
                
                # Skip if we've already added this match
                if match_data['data_idx'] in added_indices:
                    continue
                    
                final_score = match_data['final_score']
                
                # Only add if above absolute minimum (20%)
                if final_score >= CONFIDENCE_TIER_REJECT:
                    row = match_data['row']
                    added_indices.add(match_data['data_idx'])
                    
                    # Determine confidence tier for additional matches
                    if final_score < CONFIDENCE_TIER_REVIEW:
                        conf_tier = 'LOW'
                        conf_label = 'Low Confidence - Analyst Review Recommended'
                    else:
                        conf_tier = 'REVIEW'
                        conf_label = 'Analyst Review'
                    
                    # Build match info for additional matches using centralized method
                    match_info = self._build_match_info_dict(
                        match_data, row, conf_tier, conf_label, include_full_dimensions=False
                    )
            matches.append(match_info)
        
        return matches
    
    def classify_control(self, input_description: str, top_n: int = 5) -> Dict:
        """
        Production-ready method to classify a new control as "existing" or "new".
        
        This is the main method for production use - it determines if a control already exists
        in the inventory or if it's genuinely new. This prevents duplicate controls.
        
        Args:
            input_description: The new control description to classify
            top_n: Number of top matches to consider (default: 5)
            
        Returns:
            Dictionary with:
            - status: ControlMatchStatus enum (EXACT_DUPLICATE, NEAR_DUPLICATE, EXISTING, SIMILAR, NEW)
            - confidence: Confidence level (0.0 to 1.0)
            - best_match: Best matching control (if any)
            - all_matches: All top matches
            - recommendation: Human-readable recommendation
            - is_duplicate: Boolean indicating if this is likely a duplicate
            - should_reject: Boolean indicating if this control should be rejected
        """
        if self.vectorized_controls is None:
            raise ValueError("Similarity index not built. Call build_similarity_index() first.")
        
        # Validate input
        if not input_description or len(input_description.strip()) < 10:
            return {
                'status': ControlMatchStatus.NEW.value,
                'status_enum': ControlMatchStatus.NEW,
                'confidence': 1.0,
                'best_match': None,
                'all_matches': [],
                'recommendation': 'Control description too short to analyze. Please provide a complete description.',
                'is_duplicate': False,
                'should_reject': False,
                'error': 'Description too short'
            }
        
        try:
            # Find best matches
            matches = self.find_best_match(input_description, top_n=top_n)
            
            if not matches:
                # No matches found - this is definitely a new control
                return {
                    'status': ControlMatchStatus.NEW.value,
                    'status_enum': ControlMatchStatus.NEW,
                    'confidence': 1.0,
                    'best_match': None,
                    'all_matches': [],
                    'recommendation': 'No similar controls found. This appears to be a new control that should be added to the inventory.',
                    'is_duplicate': False,
                    'should_reject': False
                }
            
            # Get best match
            best_match = matches[0]
            best_score = best_match['similarity_score']
            
            # Classify based on score thresholds
            if best_score >= self.THRESHOLD_EXACT_DUPLICATE:
                status = ControlMatchStatus.EXACT_DUPLICATE
                is_duplicate = True
                should_reject = True
                confidence = min(1.0, best_score)
                recommendation = (
                    f"EXACT DUPLICATE DETECTED ({(best_score*100):.1f}% match). "
                    f"This control already exists in the inventory (Control ID: {best_match.get('control_id', 'N/A')}). "
                    f"DO NOT ADD - this is a duplicate control."
                )
            elif best_score >= self.THRESHOLD_NEAR_DUPLICATE:
                status = ControlMatchStatus.NEAR_DUPLICATE
                is_duplicate = True
                should_reject = True
                confidence = min(0.99, best_score)
                recommendation = (
                    f"NEAR DUPLICATE DETECTED ({(best_score*100):.1f}% match). "
                    f"This control is very similar to an existing control (Control ID: {best_match.get('control_id', 'N/A')}). "
                    f"REVIEW CAREFULLY - likely a duplicate. Consider using the existing control instead."
                )
            elif best_score >= self.THRESHOLD_EXISTING:
                status = ControlMatchStatus.EXISTING
                is_duplicate = False
                should_reject = False
                confidence = best_score
                recommendation = (
                    f"SIMILAR CONTROL EXISTS ({(best_score*100):.1f}% match). "
                    f"A similar control already exists (Control ID: {best_match.get('control_id', 'N/A')}). "
                    f"REVIEW to determine if this is truly new or if the existing control can be used/modified."
                )
            elif best_score >= self.THRESHOLD_SIMILAR:
                status = ControlMatchStatus.SIMILAR
                is_duplicate = False
                should_reject = False
                confidence = best_score
                recommendation = (
                    f"SOMEWHAT SIMILAR CONTROL EXISTS ({(best_score*100):.1f}% match). "
                    f"A somewhat similar control exists (Control ID: {best_match.get('control_id', 'N/A')}). "
                    f"This may be a new control, but review the similar control to ensure no overlap."
                )
            else:
                status = ControlMatchStatus.NEW
                is_duplicate = False
                should_reject = False
                confidence = 1.0 - best_score  # Confidence that it's new
                recommendation = (
                    f"NEW CONTROL (best match: {(best_score*100):.1f}% similarity). "
                    f"No similar controls found. This appears to be a genuinely new control that can be added to the inventory."
                )
            
            if self.enable_logging:
                logger.info(
                    f"Control classified: status={status.value}, score={best_score:.3f}, "
                    f"control_id={best_match.get('control_id', 'N/A')}"
                )
            
            return {
                'status': status.value,  # Convert enum to string for JSON serialization
                'status_enum': status,   # Keep enum for internal use
                'confidence': confidence,
                'best_match': best_match,
                'all_matches': matches,
                'recommendation': recommendation,
                'is_duplicate': is_duplicate,
                'should_reject': should_reject,
                'best_score': best_score,
                'match_count': len(matches)
            }
            
        except Exception as e:
            if self.enable_logging:
                logger.error(f"Error classifying control: {str(e)}", exc_info=True)
            
            return {
                'status': ControlMatchStatus.NEW.value,
                'status_enum': ControlMatchStatus.NEW,
                'confidence': 0.5,
                'best_match': None,
                'all_matches': [],
                'recommendation': f'Error analyzing control: {str(e)}. Please review manually.',
                'is_duplicate': False,
                'should_reject': False,
                'error': str(e)
            }
    
    def check_duplicate(self, input_description: str) -> Dict:
        """
        Quick duplicate check - returns True if control is likely a duplicate.
        
        This is a faster method for quick duplicate detection without full classification.
        
        Args:
            input_description: The control description to check
            
        Returns:
            Dictionary with:
            - is_duplicate: Boolean
            - confidence: Confidence level
            - best_match: Best matching control (if duplicate)
        """
        classification = self.classify_control(input_description, top_n=1)
        
        return {
            'is_duplicate': classification['is_duplicate'],
            'confidence': classification['confidence'],
            'best_match': classification['best_match'],
            'status': classification['status'].value,
            'score': classification.get('best_score', 0.0)
        }
    
    def batch_classify_controls(self, descriptions: List[str]) -> List[Dict]:
        """
        Batch classify multiple controls for production efficiency.
        
        Args:
            descriptions: List of control descriptions to classify
            
        Returns:
            List of classification results
        """
        results = []
        
        for idx, desc in enumerate(descriptions):
            try:
                result = self.classify_control(desc)
                result['input_index'] = idx
                results.append(result)
            except Exception as e:
                if self.enable_logging:
                    logger.error(f"Error classifying control at index {idx}: {str(e)}")
                results.append({
                    'input_index': idx,
                    'status': ControlMatchStatus.NEW.value,
                    'status_enum': ControlMatchStatus.NEW,
                    'confidence': 0.0,
                    'error': str(e),
                    'is_duplicate': False,
                    'should_reject': False
                })
        
        return results
    
    def _generate_match_explanation(self, match_data: Dict) -> str:
        """
        Generate a concise, human-readable explanation of why this control was matched.
        This provides audit-defensible rationale for the match.
        Focuses on key insights and highlights critical mismatches.
        """
        # Check for exact match first
        if match_data.get('is_exact_match', False):
            return "Exact match: Identical control descriptions. This is a perfect match with 100% alignment across all dimensions."
        
        explanations = match_data['explanations']
        scores = match_data['dimension_scores']
        weighted_score = match_data['weighted_score']
        
        parts = []
        
        # CRITICAL: Check for mismatches first (these should be highlighted)
        # System mismatch is critical
        if scores.get('system', 1.0) == 0.0:
            parts.append(f"⚠️ CRITICAL MISMATCH: {explanations.get('system', 'System mismatch')}")
        
        # Control purpose mismatch is critical
        if scores.get('control_purpose', 1.0) == 0.0:
            parts.append(f"⚠️ CRITICAL MISMATCH: {explanations.get('control_purpose', 'Control purpose mismatch')}")
        
        # Lifecycle stage mismatch is critical
        if scores.get('lifecycle_stage', 1.0) == 0.0:
            parts.append(f"⚠️ CRITICAL MISMATCH: {explanations.get('lifecycle_stage', 'Lifecycle stage mismatch')}")
        
        # Data domain mismatch is critical
        if scores.get('data_domain', 1.0) == 0.0:
            parts.append(f"⚠️ CRITICAL MISMATCH: {explanations.get('data_domain', 'Data domain mismatch')}")
        
        # Risk domain mismatch
        if scores.get('risk_domain', 1.0) == 0.0:
            parts.append(f"⚠️ RISK DOMAIN MISMATCH: {explanations.get('risk_domain', 'Risk domain mismatch')}")
        
        # If there are critical mismatches, emphasize them
        if parts:
            parts.append("These mismatches indicate this is likely NOT the same control, despite similar language.")
            return " ".join(parts)
        
        # For exact matches in key dimensions, provide concise explanations
        # System match (most important for control identification)
        if scores.get('system', 0.0) >= 0.9:
            # Extract just the key info from explanation (avoid keyword dumps)
            sys_expl = explanations['system']
            if 'Exact system match' in sys_expl:
                # Extract system name if available
                import re
                match = re.search(r'Exact system match:\s*(.+)', sys_expl)
                if match:
                    parts.append(f"Exact system match: {match.group(1).strip()}")
                else:
                    parts.append("Exact system match")
            elif scores.get('system', 0.0) >= 0.8:
                parts.append("Strong system alignment")
        
        # Control purpose match (NEW - critical for functional equivalence)
        if scores.get('control_purpose', 0.0) >= 0.9:
            purpose_expl = explanations.get('control_purpose', '')
            if 'Exact control purpose match' in purpose_expl:
                match = re.search(r'Exact control purpose match:\s*(.+)', purpose_expl)
                if match:
                    parts.append(f"Exact control purpose match: {match.group(1).strip()}")
                else:
                    parts.append("Exact control purpose match")
            elif scores.get('control_purpose', 0.0) >= 0.8:
                parts.append("Strong control purpose alignment")
        
        # Activity match
        if scores.get('activity', 0.0) >= 0.9:
            act_expl = explanations['activity']
            if 'Exact activity match' in act_expl:
                match = re.search(r'Exact activity match:\s*(.+)', act_expl)
                if match:
                    parts.append(f"Exact activity match: {match.group(1).strip()}")
                else:
                    parts.append("Exact activity match")
            elif scores['activity'] >= 0.8:
                parts.append("Strong activity alignment")
        
        # Lifecycle stage match (NEW - critical)
        if scores.get('lifecycle_stage', 0.0) >= 0.9:
            lifecycle_expl = explanations.get('lifecycle_stage', '')
            if 'Exact lifecycle stage match' in lifecycle_expl:
                match = re.search(r'Exact lifecycle stage match:\s*(.+)', lifecycle_expl)
                if match:
                    parts.append(f"Exact lifecycle stage match: {match.group(1).strip()}")
                else:
                    parts.append("Exact lifecycle stage match")
            elif scores.get('lifecycle_stage', 0.0) >= 0.8:
                parts.append("Strong lifecycle stage alignment")
        
        # Data domain match (NEW - critical)
        if scores.get('data_domain', 0.0) >= 0.9:
            data_domain_expl = explanations.get('data_domain', '')
            if 'Exact data domain match' in data_domain_expl:
                match = re.search(r'Exact data domain match:\s*(.+)', data_domain_expl)
                if match:
                    parts.append(f"Exact data domain match: {match.group(1).strip()}")
                else:
                    parts.append("Exact data domain match")
            elif scores.get('data_domain', 0.0) >= 0.8:
                parts.append("Strong data domain alignment")
        
        # Risk domain match
        if scores.get('risk_domain', 0.0) >= 0.9:
            risk_expl = explanations.get('risk_domain', '')
            if 'Exact risk domain match' in risk_expl:
                match = re.search(r'Exact risk domain match:\s*(.+)', risk_expl)
                if match:
                    parts.append(f"Exact risk domain match: {match.group(1).strip()}")
                else:
                    parts.append("Exact risk domain match")
            elif scores.get('risk_domain', 0.0) >= 0.8:
                parts.append("Strong risk domain alignment")
        
        # Frequency match
        if scores.get('frequency', 0.0) >= 0.9:
            freq_expl = explanations['frequency']
            if 'Exact frequency match' in freq_expl:
                match = re.search(r'Exact frequency match:\s*(.+)', freq_expl)
                if match:
                    parts.append(f"Exact frequency match: {match.group(1).strip()}")
                else:
                    parts.append("Exact frequency match")
            elif scores['frequency'] >= 0.8:
                parts.append("Strong frequency alignment")
        
        # Trigger/Response match
        if scores['trigger_response'] >= 0.8:
            parts.append("Strong error detection and remediation alignment")
        
        # Evidence match
        if scores['evidence'] >= 0.8:
            parts.append("Strong evidence retention alignment")
        
        # Add overall summary based on weighted score
        if weighted_score >= 0.95:
            parts.append("Excellent match with near-perfect alignment across all key dimensions.")
        elif weighted_score >= 0.85:
            parts.append("Very strong match with high alignment across key dimensions.")
        elif weighted_score >= 0.75:
            parts.append("Strong match with good alignment across key dimensions.")
        elif weighted_score >= 0.6:
            parts.append("Moderate match with some alignment.")
        else:
            parts.append("Partial match with limited alignment.")
        
        # If no specific dimension highlights, provide semantic similarity explanation
        if len(parts) == 1 and 'match' in parts[0].lower() and 'alignment' in parts[0].lower():
            # Add semantic context
            base_score = match_data.get('base_score', 0)
            if base_score >= 0.9:
                parts.insert(0, "Very high semantic similarity")
            elif base_score >= 0.7:
                parts.insert(0, "High semantic similarity")
        
        return ". ".join(parts) if parts else "Match found based on semantic similarity analysis."
    
    def extract_key_terms(self, description: str, top_n: int = 10) -> List[str]:
        """Extract key terms from a description using TF-IDF"""
        if not hasattr(self.base_vectorizer, 'vocabulary_') or self.base_vectorizer.vocabulary_ is None:
            return []
        
        clean_desc = self._clean_text(description)
        vector = self.base_vectorizer.transform([clean_desc])
        
        # Get feature names
        feature_names = self.base_vectorizer.get_feature_names_out()
        
        # Get top terms
        scores = vector.toarray()[0]
        top_indices = np.argsort(scores)[::-1][:top_n]
        
        return [feature_names[i] for i in top_indices if scores[i] > 0]

    def get_inventory_stats(self) -> Dict:
        """
        Get statistics about the control inventory for production monitoring.
        
        Returns:
            Dictionary with inventory statistics
        """
        if self.control_data is None or len(self.control_data) == 0:
            return {
                'total_controls': 0,
                'error': 'No control data loaded'
            }
        
        try:
            stats = {
                'total_controls': len(self.control_data),
                'controls_with_ids': len(self.control_data[self.control_data['control_id'].notna() & (self.control_data['control_id'] != '')]),
                'controls_with_descriptions': len(self.control_data[
                    self.control_data['control_description'].notna() & 
                    (self.control_data['control_description'].astype(str).str.len() > 10)
                ]),
                'unique_control_ids': self.control_data['control_id'].nunique() if 'control_id' in self.control_data.columns else 0,
                'unique_risk_categories': self.control_data['risk_category'].nunique() if 'risk_category' in self.control_data.columns else 0,
                'unique_control_owners': self.control_data['control_owner'].nunique() if 'control_owner' in self.control_data.columns else 0,
            }
            
            # Frequency distribution
            if 'frequency' in self.control_data.columns:
                freq_counts = self.control_data['frequency'].value_counts().to_dict()
                stats['frequency_distribution'] = {str(k): int(v) for k, v in freq_counts.items()}
            
            # Risk category distribution
            if 'risk_category' in self.control_data.columns:
                risk_counts = self.control_data['risk_category'].value_counts().head(10).to_dict()
                stats['top_risk_categories'] = {str(k): int(v) for k, v in risk_counts.items()}
            
            # Index status
            stats['index_built'] = self.vectorized_controls is not None
            if self.vectorized_controls is not None:
                stats['indexed_controls'] = self.vectorized_controls.shape[0]
            
            return stats
            
        except Exception as e:
            if self.enable_logging:
                logger.error(f"Error getting inventory stats: {str(e)}", exc_info=True)
            return {
                'total_controls': len(self.control_data) if self.control_data is not None else 0,
                'error': str(e)
            }
    
    def clear_cache(self):
        """Clear internal caches for memory management in production"""
        self._attribute_cache.clear()
        self._similarity_cache.clear()
        if self.enable_logging:
            logger.info("ControlMatcher cache cleared")
    
    def get_system_status(self) -> Dict:
        """
        Get system status including whether sentence transformers are being used.
        Useful for debugging and verification.
        """
        status = {
            'sentence_transformers_available': SENTENCE_TRANSFORMERS_AVAILABLE,
            'semantic_model_loaded': self.semantic_model is not None,
            'use_semantic_similarity': self.use_semantic_similarity,
            'semantic_embeddings_generated': self.semantic_embeddings is not None,
            'total_controls_loaded': len(self.control_data) if self.control_data is not None else 0,
            'similarity_index_built': self.vectorized_controls is not None,
        }
        
        if self.semantic_embeddings is not None:
            status['semantic_embeddings_shape'] = self.semantic_embeddings.shape
        
        return status
