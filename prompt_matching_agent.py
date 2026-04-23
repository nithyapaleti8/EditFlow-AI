import json
import os
import time
import re
import vertexai
from vertexai.preview.generative_models import GenerativeModel
from google.oauth2 import service_account
from utils.gcs_manager import GCSManager

# ═════════════════════════════════════════════════════════════════════════════
# INTELLIGENT PROMPT PARSER - PICTURE PERFECT EDITION
# ═════════════════════════════════════════════════════════════════════════════
# NEW: This replaces the old Gemini-based intent classification
# NOW: Extracts duration, sequence, quality, product focus using regex patterns
# BENEFIT: Instant parsing, no API calls, precise extraction

class IntelligentPromptParser:
    """Parse user queries for duration, sequence, quality, and style."""
    
    def __init__(self):
        self.duration_patterns = [
            r'(\d+)\s*(?:second|sec|s)\s*(?:reel|video|clip)',
            r'create\s+(?:a\s+)?(\d+)\s*(?:second|sec|s)',
            r'(\d+)\s*(?:second|sec|s)\s+(?:video|reel)',
        ]
        
    def parse(self, query: str) -> dict:
        """
        MAIN METHOD: Extract structured intent from user query.
        
        Returns dict with:
        - duration_sec: Exact duration (30, 60, 120, etc)
        - sequence: List of objects/actions in order
        - quality_filter: HIGH, MEDIUM, or LOW
        - product_focus: Primary subject (sunscreen, phone, etc)
        - style: Visual style (cinematic, vintage, fast_paced)
        - exclusions: Quality gates (blur, dark, shaky)
        """
        result = {
            "original_query": query,
            "duration_sec": self._extract_duration(query),
            "sequence": self._extract_sequence(query),
            "quality_filter": self._extract_quality(query),
            "product_focus": self._extract_product(query),
            "style": self._extract_style(query),
            "exclusions": self._extract_exclusions(query),
        }
        return result
    
    def _extract_duration(self, query: str) -> float:
        """
        Extract total duration from query.
        
        Examples:
        - "Create a 30 second reel" → 30.0
        - "Generate 120 second video" → 120.0
        - "Make a 45s clip" → 45.0
        - "Create a reel" → 30.0 (default)
        """
        q_lower = query.lower()
        for pattern in self.duration_patterns:
            match = re.search(pattern, q_lower)
            if match:
                try:
                    duration = float(match.group(1))
                    print(f"  ✓ Extracted duration: {duration}s")
                    return duration
                except (ValueError, IndexError):
                    pass
        print(f"  ⚠ No duration found, using default: 30.0s")
        return 30.0  # Default to 30 seconds
    
    def _extract_sequence(self, query: str) -> list:
        """
        Extract narrative sequence from query.
        
        Examples:
        - "Starts from bottle, then apply, then happy" → [bottle, apply, happy]
        - "First show product, then demo, then results" → [product, demo, results]
        - "Before and after comparison" → [before_state, after_state]
        """
        q_lower = query.lower()
        sequence = []
        
        # Pattern 1: "start(s) with/from X, then Y"
        if re.search(r'(?:starts?|begin)\s+(?:from|with)', q_lower):
            seq_match = re.search(
                r'(?:starts?|begin)\s+(?:from|with)\s+(.+?)(?:\.|$)',
                q_lower
            )
            if seq_match:
                seq_text = seq_match.group(1)
                
                # Check for "ends with" pattern inside the sequence text
                end_match = re.search(r'(.*?)\s+(?:ends?|finish(?:es)?)\s+(?:with|by|at)\s+(.+)', seq_text)
                if end_match:
                    sequence.append({"name": end_match.group(1).strip(), "order": 1, "min_duration_sec": 1.5, "max_duration_sec": 8.0})
                    sequence.append({"name": end_match.group(2).strip(), "order": 2, "min_duration_sec": 1.5, "max_duration_sec": 8.0})
                    print(f"  ✓ Sequence start/end detected: {end_match.group(1).strip()} -> {end_match.group(2).strip()}")
                else:
                    items = re.split(r'(?:,|then|and)\s*', seq_text)
                    for idx, item in enumerate(items):
                        item = item.strip()
                        if item and item not in ['the', 'a', 'an']:
                            sequence.append({
                                "name": item,
                                "order": idx + 1,
                                "min_duration_sec": 1.5,
                                "max_duration_sec": 8.0,
                            })
                            print(f"  ✓ Sequence item {idx+1}: {item}")
        
        # Pattern 2: "before and after"
        elif 'before' in q_lower and 'after' in q_lower:
            sequence = [
                {"name": "before_state", "order": 1, "min_duration_sec": 1.0, "max_duration_sec": 5.0},
                {"name": "after_state", "order": 2, "min_duration_sec": 1.0, "max_duration_sec": 5.0},
            ]
            print(f"  ✓ Detected before/after comparison")
        
        if not sequence:
            print(f"  ✓ Sequence structuring delegated to AI Director pipeline.")
        
        return sequence
    
    def _extract_quality(self, query: str) -> str:
        """
        Extract quality requirement.
        
        HIGH: blur_score >= 90, confidence >= 0.85 (strictest)
        MEDIUM: blur_score >= 70, confidence >= 0.70 (default)
        LOW: blur_score >= 40, confidence >= 0.50
        """
        q_lower = query.lower()
        if re.search(r'high\s*quality|pristine|crystal|clear', q_lower):
            print(f"  ✓ Quality: HIGH")
            return "HIGH"
        elif re.search(r'low\s*quality|loose|flexible', q_lower):
            print(f"  ✓ Quality: LOW")
            return "LOW"
        print(f"  ✓ Quality: MEDIUM (default)")
        return "MEDIUM"  # Default
    
    def _extract_product(self, query: str) -> str:
        """
        Extract product/subject focus.
        
        Examples:
        - "On sunscreen product" → "sunscreen"
        - "For iPhone" → "phone"
        - "About Nike shoes" → "shoe"
        """
        q_lower = query.lower()
        keywords = ['sunscreen', 'lotion', 'phone', 'watch', 'shoe', 'shirt', 'car', 'product']
        for keyword in keywords:
            if keyword in q_lower:
                print(f"  ✓ Product focus: {keyword}")
                return keyword
        return None
    
    def _extract_style(self, query: str) -> str:
        """
        Extract visual style requirement.
        
        Examples:
        - "Cinematic feel" → "cinematic"
        - "Vintage 90s look" → "vintage"
        - "Fast-paced energy" → "fast_paced"
        """
        q_lower = query.lower()
        styles = {
            'cinematic': ['cinematic', 'film', 'dramatic'],
            'vintage': ['vintage', '90s', 'retro'],
            'fast_paced': ['fast', 'rapid', 'quick', 'energetic'],
        }
        for style, keywords in styles.items():
            for keyword in keywords:
                if keyword in q_lower:
                    print(f"  ✓ Style: {style}")
                    return style
        return None
    
    def _extract_exclusions(self, query: str) -> list:
        """
        Extract patterns to EXCLUDE from output.
        
        Examples:
        - "Remove blurry frames" → ["blur"]
        - "No dark shots" → ["dark"]
        - "Skip shaky video" → ["shaky"]
        """
        q_lower = query.lower()
        exclusions = []
        exclusion_map = {
            'blur': r'(?:remove|no|skip|exclude)\s+(?:blurry|blur)',
            'dark': r'(?:remove|no|skip)\s+(?:dark|underexposed)',
            'shaky': r'(?:remove|no|skip)\s+(?:shaky|unstable)',
        }
        for exclusion_type, pattern in exclusion_map.items():
            if re.search(pattern, q_lower):
                exclusions.append(exclusion_type)
                print(f"  ✓ Exclusion rule: {exclusion_type}")
        return exclusions


def run_prompt_matching(query: str):
    """
    PICTURE-PERFECT IMPLEMENTATION:
    Analyzes user query and extracts ALL structured intent at once.
    
    NEW vs OLD:
    - OLD: Used Gemini API to classify intent (slow, 1 API call)
    - NEW: Regex-based parser extracts everything (instant, no API call)
    
    Returns: {
        "intent": "assemble" (always, for video generation),
        "target_videos": [], # Video discovery is now handled by main_app.py session logic
        "parsed_prompt": {
            duration_sec,
            sequence: [{name, order, min_duration, max_duration}, ...],
            quality_filter: HIGH/MEDIUM/LOW,
            product_focus,
            style,
            exclusions: [blur, dark, shaky, ...]
        }
    }
    """
    print("\n" + "="*80)
    print("INTELLIGENT PROMPT MATCHING (PICTURE-PERFECT EDITION)")
    print("="*80)
    print(f"User Query: {query}\n")
    
    # Parse the query using intelligent parser
    parser = IntelligentPromptParser()
    parsed = parser.parse(query)
    
    # Default intent is always "assemble" (create video)
    intent = "assemble"
    
    # Video discovery is delegated to the session context in main_app.py
    # This prevents the agent from scanning unrelated files in the bucket.
    videos = []
    
    return {
        "intent": intent,
        "target_videos": videos,
        "parsed_prompt": parsed
    }
