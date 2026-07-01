"""
Query Understanding Engine (v2 - Production Optimized)
"""

import json
import re
import logging
import unicodedata
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Any, Optional, Union
from rapidfuzz import process

# --------------------------------------------------
# DATA CLASSES
# --------------------------------------------------

@dataclass
class QueryObject:
    """Structured representation of a processed query."""
    original_query: str
    normalized_query: str
    language: str = "en"
    entities: List[str] = field(default_factory=list)
    tyre_ids: List[str] = field(default_factory=list)
    is_follow_up: bool = False

# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------

DEFAULT_DICTIONARY_PATH = Path(__file__).parent.parent / "knowledge_base" / "tyre_dictionary.json"
DEFAULT_FUZZY_THRESHOLD = 85

DEFAULT_PIPELINE_CONFIG = {
    "unicode_norm": True,
    "remove_punct": True,
    "remove_noise": True,
    "fuzzy_correct": True,
    "expand_abbrev": True,
    "replace_synonyms": True,
    "normalize_space": True
}

# --------------------------------------------------
# PIPELINE CLASS (SINGLETON)
# --------------------------------------------------

class QueryUnderstandingEngine:
    """
    A production-ready NLP pipeline for normalizing tyre-related search queries.
    Implements the Singleton pattern to ensure only one instance exists.
    """

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(QueryUnderstandingEngine, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(
        self, 
        dictionary_path: Union[str, Path] = DEFAULT_DICTIONARY_PATH,
        fuzzy_threshold: int = DEFAULT_FUZZY_THRESHOLD,
        pipeline_config: Optional[Dict[str, bool]] = None,
        debug_mode: bool = False
    ) -> None:
        
        # Prevent re-initialization of the Singleton
        if self._initialized:
            return
            
        self.dictionary_path = Path(dictionary_path)
        self.fuzzy_threshold = fuzzy_threshold
        self.config = pipeline_config or DEFAULT_PIPELINE_CONFIG
        
        # Statistics Tracking
        self.stats = {
            "queries_processed": 0,
            "corrections_made": 0,
            "abbreviations_expanded": 0,
            "synonyms_replaced": 0
        }
        
        # Setup Logger
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.DEBUG if debug_mode else logging.WARNING)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(levelname)s: %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

        # Pre-compiled Regex Patterns
        self.punct_pattern = re.compile(r'[^\w\s\-\/\.]')
        self.space_pattern = re.compile(r'\s+')
        
        # Match words containing numbers, or fully uppercase alphanumeric/spec strings
        self.skip_fuzzy_pattern = re.compile(r'^([A-Z0-9\/\.\-]+)$|.*\d.*', re.IGNORECASE)
        self.synonym_patterns: Dict[str, re.Pattern] = {}

        # Tyre ID extraction pattern (simple number matching, can be enhanced)
        self.tyre_id_pattern = re.compile(r'\b(\d{2,4})\b')

        # Follow-up detection (brief list of patterns)
        self.follow_up_patterns = [
            re.compile(p, re.IGNORECASE) for p in [
                r"^(?:tell\s+me\s+more|more\s+details?|elaborate)",
                r"^(?:explain\s+more|why\s+is\s+that|what\s+else)",
                r"^(?:can\s+you\s+explain|go\s+on|continue)",
                r"^(?:and\??|so\??|meaning\??|how\s+so)",
                r"^(?:what\s+do\s+you\s+mean|what\s+about\s+it)",
                r"^(?:is\s+(?:that|it|this)\s+(?:bad|good|safe|okay|dangerous))",
                r"^(?:should\s+i\s+replace\s+(?:it|this|that))",
                r"^(?:replace\s+(?:it|this|that))",
                r"^(?:what\s+(?:is|went)\s+wrong\s+with\s+(?:it|this|that))",
                r"^(?:why\s+is\s+(?:it|this|that)\s+(?:critical|risky|bad|unsafe|worn|damaged))",
                r"^(?:is\s+(?:it|this|that)\s+safe)",
                r"^(?:what\s+(?:should|can)\s+i\s+do)",
                r"^(?:what\s+(?:next|now))",
                r"^(?:how\s+(?:to\s+fix|can\s+i\s+fix)\s+(?:it|this|that))",
            ]
        ]

        # Cache variables
        self._corrections: Dict[str, str] = {}
        self._abbreviations: Dict[str, str] = {}
        self._synonyms: Dict[str, str] = {}
        self._noise_words: Set[str] = set()

        # Initialize dictionary cache
        self.reload_dictionary()
        
        self._initialized = True

    # -----------------------
    # Dictionary Management
    # -----------------------

    def reload_dictionary(self) -> None:
        """Loads and validates the dictionary JSON, caching into memory."""
        try:
            if not self.dictionary_path.exists():
                self.logger.error(f"Dictionary not found at {self.dictionary_path}. Using empty mappings.")
                self._validate_and_cache_data({})
                return

            with open(self.dictionary_path, "r", encoding="utf-8") as file:
                data = json.load(file)
                
            if not isinstance(data, dict):
                raise ValueError("JSON root must be a dictionary.")
                
            self._validate_and_cache_data(data)
            self.logger.debug("Dictionary loaded and cached successfully.")
                
        except json.JSONDecodeError as e:
            self.logger.error(f"Invalid JSON format: {e}")
            self._validate_and_cache_data({})
        except Exception as e:
            self.logger.error(f"Unexpected error loading dictionary: {e}")
            self._validate_and_cache_data({})

    def _validate_and_cache_data(self, data: Dict[str, Any]) -> None:
        """Extracts values, validates types, and builds optimized lookup structures."""
        
        def safe_dict(key: str) -> Dict[str, str]:
            val = data.get(key, {})
            return val if isinstance(val, dict) else {}

        self._corrections = safe_dict("corrections")
        self._abbreviations = safe_dict("abbreviations")
        self._synonyms = safe_dict("synonyms")
        
        noise_words_raw = data.get("noise_words", [])
        self._noise_words = set(noise_words_raw) if isinstance(noise_words_raw, list) else set()

        self.synonym_patterns = {
            old: re.compile(rf"\b{re.escape(old)}\b", flags=re.IGNORECASE)
            for old in self._synonyms.keys()
        }

    # -----------------------
    # Preprocessing Steps
    # -----------------------

    def _fuzzy_correct_word(self, word: str) -> str:
        """Corrects spelling but explicitly skips tyre sizes, IDs, and numbers."""
        if not self.config.get("fuzzy_correct", True):
            return word

        if self.skip_fuzzy_pattern.match(word):
            self.logger.debug(f"Skipping fuzzy correct for spec/ID: {word}")
            return word

        if word in self._corrections:
            self.stats["corrections_made"] += 1
            return self._corrections[word]

        choices = list(self._corrections.keys())
        if not choices:
            return word

        match = process.extractOne(word, choices, score_cutoff=self.fuzzy_threshold)
        if match:
            matched_word = match[0]
            self.stats["corrections_made"] += 1
            return self._corrections[matched_word]

        return word

    def _process_tokens(self, query: str) -> str:
        """Tokenizes query to process noise words, spelling, and abbreviations."""
        words = query.split()
        cleaned_words: List[str] = []

        for word in words:
            # Noise word removal
            if self.config.get("remove_noise", True) and word in self._noise_words:
                continue

            # Spelling correction
            word = self._fuzzy_correct_word(word)

            # Abbreviation expansion
            if self.config.get("expand_abbrev", True) and word in self._abbreviations:
                word = self._abbreviations[word]
                self.stats["abbreviations_expanded"] += 1

            cleaned_words.append(word)

        return " ".join(cleaned_words)

    def _replace_synonyms(self, query: str) -> str:
        """Replaces synonyms using pre-compiled regex word boundaries."""
        if not self.config.get("replace_synonyms", True):
            return query

        original_query = query
        for old, pattern in self.synonym_patterns.items():
            query, subs_made = pattern.subn(self._synonyms[old], query)
            if subs_made > 0:
                self.stats["synonyms_replaced"] += subs_made
                
        return query

    def _extract_tyre_ids(self, normalized: str) -> List[str]:
        """Extract potential tyre IDs from the normalized query."""
        return list(set(self.tyre_id_pattern.findall(normalized)))

    def _is_follow_up(self, original: str) -> bool:
        """Detect if the query is a follow-up based on simple patterns."""
        for pattern in self.follow_up_patterns:
            if pattern.search(original):
                return True
        return False

    # -----------------------
    # Main Pipeline Execution
    # -----------------------

    def normalize_query(self, query: str) -> QueryObject:
        """
        Executes the full configured query normalization pipeline.
        Returns a QueryObject containing original and normalized text,
        plus extracted metadata.
        """
        if not query or not isinstance(query, str):
            return QueryObject(original_query="", normalized_query="")

        self.stats["queries_processed"] += 1
        original = query

        # 1. Unicode Normalization
        if self.config.get("unicode_norm", True):
            query = unicodedata.normalize('NFKC', query)

        # 2. Lowercase
        query = query.lower()

        # 3. Punctuation Removal
        if self.config.get("remove_punct", True):
            query = self.punct_pattern.sub(" ", query)

        # 4. Token Processing (Noise, Spelling, Abbreviations)
        query = self._process_tokens(query)

        # 5. Synonym Replacement
        query = self._replace_synonyms(query)

        # 6. Whitespace Normalization
        if self.config.get("normalize_space", True):
            query = self.space_pattern.sub(" ", query).strip()

        # 7. Extract tyre IDs
        tyre_ids = self._extract_tyre_ids(query)

        # 8. Detect if follow-up
        is_follow_up = self._is_follow_up(original)

        return QueryObject(
            original_query=original,
            normalized_query=query,
            language="en",
            entities=[],   # can be expanded later
            tyre_ids=tyre_ids,
            is_follow_up=is_follow_up
        )

    def get_stats(self) -> Dict[str, int]:
        """Returns the current execution statistics."""
        return self.stats


# --------------------------------------------------
# UNIT TESTS
# --------------------------------------------------

class TestQueryUnderstandingEngine(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        # Create a dummy dictionary for testing
        cls.test_dict_path = Path("test_tyre_dict.json")
        test_data = {
            "corrections": {"michelin": "michelin", "michellin": "michelin", "tires": "tyres"},
            "abbreviations": {"rrc": "rolling resistance coefficient", "nsd": "non skid depth"},
            "synonyms": {"winter tyre": "snow tyre"},
            "noise_words": ["the", "a", "an", "is", "for"]
        }
        with open(cls.test_dict_path, "w", encoding="utf-8") as f:
            json.dump(test_data, f)
            
        cls.engine = QueryUnderstandingEngine(
            dictionary_path=cls.test_dict_path,
            debug_mode=False
        )

    @classmethod
    def tearDownClass(cls):
        if cls.test_dict_path.exists():
            cls.test_dict_path.unlink()

    def test_singleton_pattern(self):
        engine2 = QueryUnderstandingEngine()
        self.assertIs(self.engine, engine2, "Engine instances should point to the same memory location.")

    def test_unicode_normalization(self):
        query = "ＴＹres" 
        result = self.engine.normalize_query(query)
        self.assertEqual(result.normalized_query, "tyres")

    def test_skip_fuzzy_matching_for_specs(self):
        query = "michellin 205/55R16 for my car"
        result = self.engine.normalize_query(query)
        self.assertEqual(result.normalized_query, "michelin 205/55r16 my car")

    def test_abbreviation_and_noise_words(self):
        query = "what is the rrc for michellin"
        result = self.engine.normalize_query(query)
        self.assertEqual(result.normalized_query, "what rolling resistance coefficient michelin")

    def test_synonym_replacement(self):
        query = "i need a winter tyre"
        result = self.engine.normalize_query(query)
        self.assertEqual(result.normalized_query, "i need snow tyre")

    def test_pipeline_config_toggle(self):
        original_config = self.engine.config.copy()
        self.engine.config["expand_abbrev"] = False
        
        query = "test rrc"
        result = self.engine.normalize_query(query)
        self.assertEqual(result.normalized_query, "test rrc")
        
        self.engine.config = original_config

    def test_tyre_id_extraction(self):
        query = "show tyre 203 and 405"
        result = self.engine.normalize_query(query)
        self.assertIn("203", result.tyre_ids)
        self.assertIn("405", result.tyre_ids)

    def test_follow_up_detection(self):
        query = "tell me more about that"
        result = self.engine.normalize_query(query)
        self.assertTrue(result.is_follow_up)

    def test_not_follow_up(self):
        query = "show tyre 203"
        result = self.engine.normalize_query(query)
        self.assertFalse(result.is_follow_up)

if __name__ == "__main__":
    unittest.main()