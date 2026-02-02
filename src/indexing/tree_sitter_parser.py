"""
Tree-sitter parser wrapper for multi-language code parsing.
Extracts symbols, imports, and exports from source files.

Enhanced Features:
- Incremental parsing for performance
- S-expression query language support
- Improved error recovery
- Syntax highlighting queries
- Code folding ranges
- Custom query patterns
"""
import os
import hashlib
import time
import warnings
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any, Set, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum

# Suppress FutureWarning from tree_sitter_languages (known issue with deprecated API)
warnings.filterwarnings("ignore", category=FutureWarning, module="tree_sitter")

logger = logging.getLogger(__name__)

try:
    import tree_sitter
    from tree_sitter import Language, Parser, Node
    TREE_SITTER_AVAILABLE = True
    QUERY_AVAILABLE = hasattr(tree_sitter, 'Query') or (Language is not None and hasattr(Language, 'query'))
except ImportError:
    TREE_SITTER_AVAILABLE = False
    QUERY_AVAILABLE = False
    # Define placeholder types for type hints when tree-sitter not installed
    Language = None
    Parser = None
    Node = None

from src.models.symbols import (
    Symbol, SymbolType, Position, Range, 
    FileParseResult, ImportInfo, ExportInfo
)


# ============ Highlighting Token Types ============

class HighlightTokenType(str, Enum):
    """Token types for syntax highlighting."""
    KEYWORD = "keyword"
    KEYWORD_CONTROL = "keyword.control"
    KEYWORD_FUNCTION = "keyword.function"
    KEYWORD_OPERATOR = "keyword.operator"
    TYPE = "type"
    TYPE_BUILTIN = "type.builtin"
    FUNCTION = "function"
    FUNCTION_METHOD = "function.method"
    FUNCTION_BUILTIN = "function.builtin"
    VARIABLE = "variable"
    VARIABLE_PARAMETER = "variable.parameter"
    VARIABLE_BUILTIN = "variable.builtin"
    CONSTANT = "constant"
    CONSTANT_BUILTIN = "constant.builtin"
    STRING = "string"
    STRING_SPECIAL = "string.special"
    COMMENT = "comment"
    COMMENT_DOCUMENTATION = "comment.documentation"
    NUMBER = "number"
    OPERATOR = "operator"
    PUNCTUATION = "punctuation"
    PUNCTUATION_BRACKET = "punctuation.bracket"
    PUNCTUATION_DELIMITER = "punctuation.delimiter"
    TAG = "tag"
    ATTRIBUTE = "attribute"
    NAMESPACE = "namespace"
    LABEL = "label"
    EMBEDDED = "embedded"


@dataclass
class HighlightToken:
    """A syntax highlight token with position and type."""
    start_line: int
    start_column: int
    end_line: int
    end_column: int
    token_type: HighlightTokenType
    text: str = ""


@dataclass
class FoldingRange:
    """A foldable code region."""
    start_line: int
    end_line: int
    kind: str = "region"  # "comment", "imports", "region"
    collapsed_text: Optional[str] = None


@dataclass
class ParseError:
    """Detailed parse error information."""
    line: int
    column: int
    end_line: int
    end_column: int
    message: str
    node_type: str
    context: str = ""  # Surrounding code context
    recovery_suggestion: Optional[str] = None


@dataclass
class IncrementalEdit:
    """Represents an edit for incremental parsing."""
    start_byte: int
    old_end_byte: int
    new_end_byte: int
    start_point: Tuple[int, int]  # (row, column)
    old_end_point: Tuple[int, int]
    new_end_point: Tuple[int, int]


@dataclass
class QueryCapture:
    """Result from a Tree-sitter query capture."""
    node: Any  # tree_sitter.Node
    name: str  # Capture name from query (e.g., "@function.name")
    text: str
    start_line: int
    start_column: int
    end_line: int
    end_column: int
    pattern_index: int = 0


# Language file extensions mapping
LANGUAGE_EXTENSIONS: Dict[str, List[str]] = {
    "python": [".py", ".pyi"],
    "typescript": [".ts", ".tsx"],
    "javascript": [".js", ".jsx", ".mjs"],
    "go": [".go"],
}

# Reverse mapping: extension -> language
EXTENSION_TO_LANGUAGE: Dict[str, str] = {}
for lang, exts in LANGUAGE_EXTENSIONS.items():
    for ext in exts:
        EXTENSION_TO_LANGUAGE[ext] = lang


# Symbol type mappings per language
SYMBOL_NODE_TYPES: Dict[str, Dict[str, SymbolType]] = {
    "python": {
        "function_definition": SymbolType.FUNCTION,
        "class_definition": SymbolType.CLASS,
        "decorated_definition": SymbolType.FUNCTION,  # Will be resolved
    },
    "typescript": {
        "function_declaration": SymbolType.FUNCTION,
        "class_declaration": SymbolType.CLASS,
        "method_definition": SymbolType.METHOD,
        "arrow_function": SymbolType.FUNCTION,
        "variable_declarator": SymbolType.VARIABLE,
        "interface_declaration": SymbolType.INTERFACE,
        "type_alias_declaration": SymbolType.TYPE_ALIAS,
        "enum_declaration": SymbolType.ENUM,
    },
    "javascript": {
        "function_declaration": SymbolType.FUNCTION,
        "class_declaration": SymbolType.CLASS,
        "method_definition": SymbolType.METHOD,
        "arrow_function": SymbolType.FUNCTION,
        "variable_declarator": SymbolType.VARIABLE,
    },
    "go": {
        "function_declaration": SymbolType.FUNCTION,
        "method_declaration": SymbolType.METHOD,
        "type_declaration": SymbolType.TYPE_ALIAS,
    },
}


@dataclass
class CachedTree:
    """Cached parse tree with metadata for incremental parsing."""
    tree: Any  # tree_sitter.Tree
    symbols: List[Symbol]
    imports: List[ImportInfo]
    exports: List[ExportInfo]
    timestamp: float
    content: str = ""  # Original content for incremental editing
    file_path: str = ""  # File path for identification
    highlights: List[HighlightToken] = field(default_factory=list)
    folding_ranges: List[FoldingRange] = field(default_factory=list)
    errors: List[ParseError] = field(default_factory=list)


# ============ S-Expression Query Definitions ============

# Query patterns using Tree-sitter S-expression syntax
# Format: (node_type field: (child_type) @capture_name)

SYMBOL_QUERIES: Dict[str, str] = {
    "python": """
        ; Function definitions
        (function_definition
            name: (identifier) @function.name
            parameters: (parameters) @function.params
            body: (block) @function.body) @function.def
        
        ; Async function definitions
        (function_definition
            "async" @function.async
            name: (identifier) @async_function.name) @async_function.def
        
        ; Class definitions
        (class_definition
            name: (identifier) @class.name
            body: (block) @class.body) @class.def
        
        ; Class with inheritance
        (class_definition
            name: (identifier) @class_inherit.name
            superclasses: (argument_list) @class_inherit.bases) @class_inherit.def
        
        ; Method definitions (inside class)
        (class_definition
            body: (block
                (function_definition
                    name: (identifier) @method.name
                    parameters: (parameters) @method.params))) @method.class
        
        ; Decorated definitions
        (decorated_definition
            (decorator) @decorator.name
            definition: (function_definition
                name: (identifier) @decorated_function.name)) @decorated_function.def
        
        ; Lambda expressions
        (lambda (identifier) @lambda.param) @lambda.def
        
        ; Global variable assignments
        (module
            (expression_statement
                (assignment
                    left: (identifier) @variable.name))) @variable.def
    """,
    
    "typescript": """
        ; Function declarations
        (function_declaration
            name: (identifier) @function.name
            parameters: (formal_parameters) @function.params) @function.def
        
        ; Async function declarations
        (function_declaration
            "async" @function.async
            name: (identifier) @async_function.name) @async_function.def
        
        ; Arrow functions with const/let
        (lexical_declaration
            (variable_declarator
                name: (identifier) @arrow_function.name
                value: (arrow_function))) @arrow_function.def
        
        ; Class declarations
        (class_declaration
            name: (type_identifier) @class.name
            body: (class_body) @class.body) @class.def
        
        ; Class with extends
        (class_declaration
            name: (type_identifier) @class_extends.name
            (class_heritage
                (extends_clause
                    value: (_) @class_extends.parent))) @class_extends.def
        
        ; Method definitions
        (method_definition
            name: (property_identifier) @method.name
            parameters: (formal_parameters) @method.params) @method.def
        
        ; Interface declarations
        (interface_declaration
            name: (type_identifier) @interface.name
            body: (interface_body) @interface.body) @interface.def
        
        ; Type alias declarations
        (type_alias_declaration
            name: (type_identifier) @type_alias.name
            value: (_) @type_alias.value) @type_alias.def
        
        ; Enum declarations
        (enum_declaration
            name: (identifier) @enum.name
            body: (enum_body) @enum.body) @enum.def
        
        ; Export statements
        (export_statement
            declaration: (function_declaration
                name: (identifier) @exported_function.name)) @exported_function.def
        
        (export_statement
            declaration: (class_declaration
                name: (type_identifier) @exported_class.name)) @exported_class.def
    """,
    
    "javascript": """
        ; Function declarations
        (function_declaration
            name: (identifier) @function.name) @function.def
        
        ; Arrow functions
        (lexical_declaration
            (variable_declarator
                name: (identifier) @arrow_function.name
                value: (arrow_function))) @arrow_function.def
        
        ; Class declarations
        (class_declaration
            name: (identifier) @class.name) @class.def
        
        ; Method definitions
        (method_definition
            name: (property_identifier) @method.name) @method.def
        
        ; Generator functions
        (generator_function_declaration
            name: (identifier) @generator.name) @generator.def
    """,
    
    "go": """
        ; Function declarations
        (function_declaration
            name: (identifier) @function.name
            parameters: (parameter_list) @function.params
            result: (_)? @function.return) @function.def
        
        ; Method declarations
        (method_declaration
            receiver: (parameter_list) @method.receiver
            name: (field_identifier) @method.name) @method.def
        
        ; Type declarations
        (type_declaration
            (type_spec
                name: (type_identifier) @type.name
                type: (_) @type.value)) @type.def
        
        ; Interface declarations
        (type_declaration
            (type_spec
                name: (type_identifier) @interface.name
                type: (interface_type))) @interface.def
        
        ; Struct declarations
        (type_declaration
            (type_spec
                name: (type_identifier) @struct.name
                type: (struct_type))) @struct.def
    """,
}

# Import queries for each language
IMPORT_QUERIES: Dict[str, str] = {
    "python": """
        ; Simple imports: import foo
        (import_statement
            name: (dotted_name) @import.module) @import.statement
        
        ; From imports: from foo import bar
        (import_from_statement
            module_name: (dotted_name) @from_import.module
            (import_from_clause) @from_import.names) @from_import.statement
        
        ; Import with alias
        (import_statement
            name: (aliased_import
                name: (dotted_name) @aliased_import.module
                alias: (identifier) @aliased_import.alias)) @aliased_import.statement
    """,
    
    "typescript": """
        ; Named imports: import { foo } from 'bar'
        (import_statement
            (import_clause
                (named_imports) @named_import.names)
            source: (string) @named_import.source) @named_import.statement
        
        ; Default imports: import foo from 'bar'
        (import_statement
            (import_clause
                (identifier) @default_import.name)
            source: (string) @default_import.source) @default_import.statement
        
        ; Namespace imports: import * as foo from 'bar'
        (import_statement
            (import_clause
                (namespace_import
                    (identifier) @namespace_import.alias))
            source: (string) @namespace_import.source) @namespace_import.statement
        
        ; Side-effect imports: import 'bar'
        (import_statement
            source: (string) @side_effect_import.source) @side_effect_import.statement
    """,
    
    "javascript": """
        (import_statement
            (import_clause) @import.clause
            source: (string) @import.source) @import.statement
    """,
    
    "go": """
        ; Single import
        (import_declaration
            (import_spec
                path: (interpreted_string_literal) @import.path)) @import.statement
        
        ; Import with alias
        (import_declaration
            (import_spec
                name: (package_identifier) @aliased_import.alias
                path: (interpreted_string_literal) @aliased_import.path)) @aliased_import.statement
        
        ; Grouped imports
        (import_declaration
            (import_spec_list
                (import_spec
                    path: (interpreted_string_literal) @grouped_import.path))) @grouped_import.statement
    """,
}

# Syntax highlighting queries
HIGHLIGHT_QUERIES: Dict[str, str] = {
    "python": """
        ; Keywords
        ["def" "class" "async" "await" "return" "yield" "raise" "pass" "break" "continue"] @keyword
        ["if" "elif" "else" "for" "while" "try" "except" "finally" "with" "as"] @keyword.control
        ["import" "from" "as"] @keyword.control
        ["and" "or" "not" "in" "is"] @keyword.operator
        ["lambda"] @keyword.function
        
        ; Types
        (type) @type
        ["True" "False" "None"] @constant.builtin
        
        ; Functions
        (function_definition name: (identifier) @function)
        (call function: (identifier) @function.call)
        (call function: (attribute attribute: (identifier) @function.method.call))
        (decorator) @function.decorator
        
        ; Variables
        (identifier) @variable
        (parameters (identifier) @variable.parameter)
        (keyword_argument name: (identifier) @variable.parameter)
        
        ; Builtins
        ((identifier) @function.builtin
            (#match? @function.builtin "^(print|len|range|str|int|float|list|dict|set|tuple|open|input|type|isinstance|hasattr|getattr|setattr)$"))
        
        ; Strings
        (string) @string
        (interpolation) @string.special
        
        ; Comments
        (comment) @comment
        
        ; Numbers
        (integer) @number
        (float) @number
        
        ; Operators
        ["+" "-" "*" "/" "%" "**" "//" "==" "!=" "<" ">" "<=" ">=" "=" "+=" "-=" "*=" "/="] @operator
        
        ; Punctuation
        ["(" ")" "[" "]" "{" "}"] @punctuation.bracket
        ["," ":" "." ";"] @punctuation.delimiter
    """,
    
    "typescript": """
        ; Keywords
        ["function" "class" "interface" "type" "enum" "const" "let" "var" "return" "new"] @keyword
        ["if" "else" "for" "while" "do" "switch" "case" "default" "break" "continue" "try" "catch" "finally" "throw"] @keyword.control
        ["import" "export" "from" "as" "default"] @keyword.control
        ["async" "await"] @keyword
        
        ; Types
        (type_identifier) @type
        (predefined_type) @type.builtin
        ["true" "false" "null" "undefined"] @constant.builtin
        
        ; Functions
        (function_declaration name: (identifier) @function)
        (method_definition name: (property_identifier) @function.method)
        (call_expression function: (identifier) @function.call)
        
        ; Variables
        (identifier) @variable
        (required_parameter (identifier) @variable.parameter)
        (optional_parameter (identifier) @variable.parameter)
        
        ; Strings
        (string) @string
        (template_string) @string
        (template_substitution) @string.special
        
        ; Comments
        (comment) @comment
        
        ; Numbers
        (number) @number
        
        ; Operators
        ["+" "-" "*" "/" "%" "==" "!=" "===" "!==" "<" ">" "<=" ">=" "=" "=>" "&&" "||" "!" "?"] @operator
        
        ; Punctuation
        ["(" ")" "[" "]" "{" "}"] @punctuation.bracket
        ["," ":" "." ";" "?." "?."] @punctuation.delimiter
    """,
    
    "javascript": """
        ; Same as TypeScript but without type-specific patterns
        ["function" "class" "const" "let" "var" "return" "new"] @keyword
        ["if" "else" "for" "while" "do" "switch" "case" "default" "break" "continue" "try" "catch" "finally" "throw"] @keyword.control
        ["import" "export" "from" "as" "default"] @keyword.control
        ["async" "await"] @keyword
        
        (function_declaration name: (identifier) @function)
        (method_definition name: (property_identifier) @function.method)
        
        (identifier) @variable
        (string) @string
        (template_string) @string
        (comment) @comment
        (number) @number
    """,
    
    "go": """
        ; Keywords
        ["func" "type" "struct" "interface" "const" "var" "return" "package"] @keyword
        ["if" "else" "for" "range" "switch" "case" "default" "break" "continue" "fallthrough" "select"] @keyword.control
        ["import"] @keyword.control
        ["go" "defer" "chan"] @keyword
        
        ; Types
        (type_identifier) @type
        ["bool" "byte" "int" "int8" "int16" "int32" "int64" "uint" "uint8" "uint16" "uint32" "uint64" "float32" "float64" "complex64" "complex128" "string" "error"] @type.builtin
        ["true" "false" "nil" "iota"] @constant.builtin
        
        ; Functions
        (function_declaration name: (identifier) @function)
        (method_declaration name: (field_identifier) @function.method)
        (call_expression function: (identifier) @function.call)
        
        (identifier) @variable
        (interpreted_string_literal) @string
        (raw_string_literal) @string
        (comment) @comment
        (int_literal) @number
        (float_literal) @number
    """,
}

# Code folding queries - identify foldable regions
# Simplified queries to avoid syntax issues with certain Tree-sitter versions
FOLDING_QUERIES: Dict[str, str] = {
    "python": """
        (function_definition body: (block) @fold.function)
        (class_definition body: (block) @fold.class)
        (if_statement consequence: (block) @fold.if)
        (for_statement body: (block) @fold.for)
        (while_statement body: (block) @fold.while)
        (try_statement body: (block) @fold.try)
        (with_statement body: (block) @fold.with)
    """,
    
    "typescript": """
        (function_declaration body: (statement_block) @fold.function)
        (arrow_function body: (statement_block) @fold.function)
        (method_definition body: (statement_block) @fold.method)
        (class_declaration body: (class_body) @fold.class)
        (interface_declaration body: (interface_body) @fold.interface)
        (object) @fold.object
        (array) @fold.array
        (if_statement consequence: (statement_block) @fold.if)
        (for_statement body: (statement_block) @fold.for)
        (while_statement body: (statement_block) @fold.while)
        (try_statement body: (statement_block) @fold.try)
    """,
    
    "javascript": """
        (function_declaration body: (statement_block) @fold.function)
        (arrow_function body: (statement_block) @fold.function)
        (method_definition body: (statement_block) @fold.method)
        (class_declaration body: (class_body) @fold.class)
        (object) @fold.object
        (array) @fold.array
        (if_statement consequence: (statement_block) @fold.if)
        (for_statement body: (statement_block) @fold.for)
        (while_statement body: (statement_block) @fold.while)
    """,
    
    "go": """
        (function_declaration body: (block) @fold.function)
        (method_declaration body: (block) @fold.method)
        (type_declaration) @fold.type
        (struct_type) @fold.struct
        (interface_type) @fold.interface
        (if_statement consequence: (block) @fold.if)
        (for_statement body: (block) @fold.for)
        (switch_statement) @fold.switch
        (select_statement) @fold.select
    """,
}


class TreeSitterParser:
    """
    Multi-language parser using Tree-sitter.
    
    Features:
    - Supports Python, TypeScript, JavaScript, Go
    - Extracts symbols (functions, classes, methods)
    - Detects imports and exports
    - Caches parse results by file hash
    - Incremental parsing support for performance
    - S-expression query language for sophisticated analysis
    - Error recovery with detailed diagnostics
    - Syntax highlighting queries
    - Code folding range detection
    - Custom query patterns for specific tasks
    """
    
    def __init__(self, cache_enabled: bool = True, enable_queries: bool = True):
        """
        Initialize the parser.
        
        Args:
            cache_enabled: Whether to cache parse results by file hash
            enable_queries: Whether to use query-based extraction (more precise)
        """
        self.cache_enabled = cache_enabled
        self.enable_queries = enable_queries and QUERY_AVAILABLE
        self._tree_cache: Dict[str, CachedTree] = {}  # hash -> CachedTree
        self._content_cache: Dict[str, CachedTree] = {}  # file_path -> CachedTree (for incremental)
        self._parsers: Dict[str, Parser] = {}
        self._languages: Dict[str, Language] = {}  # Cached language objects
        self._queries: Dict[str, Dict[str, Any]] = {}  # language -> {query_type -> Query}
        self._languages_loaded = False
        
        if not TREE_SITTER_AVAILABLE:
            logger.warning("tree-sitter not installed. Parser will use fallback mode.")
        elif not QUERY_AVAILABLE:
            logger.info("Tree-sitter Query API not available. Using manual AST traversal.")
    
    def _get_parser(self, language: str) -> Optional[Parser]:
        """Get or create parser for a language."""
        if not TREE_SITTER_AVAILABLE:
            return None
            
        if language not in self._parsers:
            try:
                # First try tree_sitter_languages.get_parser for a pre-configured parser
                try:
                    import tree_sitter_languages
                    parser = tree_sitter_languages.get_parser(language)
                    self._parsers[language] = parser
                    # Also cache the language for queries
                    self._languages[language] = tree_sitter_languages.get_language(language)
                    return parser
                except (ImportError, Exception):
                    pass
                
                # Fallback: create parser and load language manually
                parser = Parser()
                lang = self._load_language(language)
                if lang:
                    # Use set_language() for newer tree-sitter versions
                    parser.set_language(lang)
                    self._parsers[language] = parser
                    self._languages[language] = lang
            except Exception as e:
                logger.error(f"Failed to load {language} parser: {e}")
                return None
        
        return self._parsers.get(language)
    
    def _get_language(self, language: str) -> Optional[Language]:
        """Get the language object for query operations."""
        if language not in self._languages:
            # This will also populate _languages via _get_parser
            self._get_parser(language)
        return self._languages.get(language)
    
    def _get_or_create_query(self, language: str, query_type: str) -> Optional[Any]:
        """
        Get or create a compiled query for a language.
        
        Args:
            language: The programming language
            query_type: One of 'symbol', 'import', 'highlight', 'folding'
        
        Returns:
            Compiled Tree-sitter Query object, or None if unavailable
        """
        if not self.enable_queries:
            return None
        
        lang_obj = self._get_language(language)
        if not lang_obj:
            return None
        
        # Initialize language query cache if needed
        if language not in self._queries:
            self._queries[language] = {}
        
        # Check if query already compiled
        if query_type in self._queries[language]:
            return self._queries[language][query_type]
        
        # Get the query string
        query_str = None
        if query_type == 'symbol':
            query_str = SYMBOL_QUERIES.get(language)
        elif query_type == 'import':
            query_str = IMPORT_QUERIES.get(language)
        elif query_type == 'highlight':
            query_str = HIGHLIGHT_QUERIES.get(language)
        elif query_type == 'folding':
            query_str = FOLDING_QUERIES.get(language)
        
        if not query_str:
            return None
        
        # Compile the query
        try:
            query = lang_obj.query(query_str)
            self._queries[language][query_type] = query
            return query
        except Exception as e:
            logger.warning(f"Failed to compile {query_type} query for {language}: {e}")
            return None
    
    # ============ Incremental Parsing ============
    
    def parse_incremental(
        self, 
        file_path: str, 
        new_content: str,
        edit: Optional[IncrementalEdit] = None
    ) -> FileParseResult:
        """
        Incrementally parse a file after an edit.
        
        Uses Tree-sitter's incremental parsing capability to re-parse only
        the changed portions of the file, significantly improving performance
        for large files with small edits.
        
        Args:
            file_path: Path to the file being edited
            new_content: The new file content after the edit
            edit: Description of the edit (if None, computes diff automatically)
            
        Returns:
            FileParseResult with updated symbols
        """
        start_time = time.time()
        
        language = self.detect_language(file_path)
        if not language:
            return FileParseResult(
                file=file_path,
                hash=hashlib.sha256(new_content.encode()).hexdigest(),
                language="unknown",
                errors=["Could not detect language"]
            )
        
        parser = self._get_parser(language)
        if not parser or not TREE_SITTER_AVAILABLE:
            # Fall back to full parse
            return self.parse_file(file_path, language)
        
        # Check if we have a cached tree for this file
        cached = self._content_cache.get(file_path)
        
        if cached and cached.tree and edit:
            # Perform incremental parse
            try:
                # Apply the edit to the old tree
                cached.tree.edit(
                    start_byte=edit.start_byte,
                    old_end_byte=edit.old_end_byte,
                    new_end_byte=edit.new_end_byte,
                    start_point=edit.start_point,
                    old_end_point=edit.old_end_point,
                    new_end_point=edit.new_end_point,
                )
                
                # Re-parse with the edited tree
                new_tree = parser.parse(new_content.encode(), cached.tree)
                
                logger.debug(f"Incremental parse completed for {file_path}")
                
            except Exception as e:
                logger.warning(f"Incremental parse failed, falling back to full parse: {e}")
                new_tree = parser.parse(new_content.encode())
        else:
            # No cached tree or no edit info - do full parse
            new_tree = parser.parse(new_content.encode())
        
        # Extract information from the new tree
        root = new_tree.root_node
        file_hash = hashlib.sha256(new_content.encode()).hexdigest()
        
        # Extract symbols (prefer query-based if available)
        symbols = self._extract_symbols_with_query(root, file_path, language)
        if not symbols:
            symbols = self._extract_symbols(root, file_path, language)
        
        imports = self._extract_imports(root, language)
        exports = self._extract_exports(root, language)
        errors = self._extract_errors(root, new_content, file_path)
        
        # Update the content cache for future incremental parses
        self._content_cache[file_path] = CachedTree(
            tree=new_tree,
            symbols=symbols,
            imports=imports,
            exports=exports,
            timestamp=time.time(),
            content=new_content,
            file_path=file_path,
            errors=errors
        )
        
        result = FileParseResult(
            file=file_path,
            hash=file_hash,
            language=language,
            symbols=symbols,
            imports=imports,
            exports=exports,
            node_count=self._count_nodes(root),
            parse_time_ms=(time.time() - start_time) * 1000,
            errors=[e.message for e in errors]
        )
        
        return result
    
    def compute_edit(
        self, 
        old_content: str, 
        new_content: str, 
        change_start: int, 
        change_end: int,
        replacement_length: int
    ) -> IncrementalEdit:
        """
        Compute an IncrementalEdit from edit parameters.
        
        Args:
            old_content: The original file content
            new_content: The new file content
            change_start: Byte offset where the change starts
            change_end: Byte offset where the change ends (in old content)
            replacement_length: Length of the replacement text
            
        Returns:
            IncrementalEdit suitable for parse_incremental()
        """
        def byte_to_point(content: str, byte_offset: int) -> Tuple[int, int]:
            """Convert byte offset to (row, column) point."""
            lines = content[:byte_offset].split('\n')
            row = len(lines) - 1
            col = len(lines[-1]) if lines else 0
            return (row, col)
        
        start_point = byte_to_point(old_content, change_start)
        old_end_point = byte_to_point(old_content, change_end)
        new_end_byte = change_start + replacement_length
        new_end_point = byte_to_point(new_content, new_end_byte)
        
        return IncrementalEdit(
            start_byte=change_start,
            old_end_byte=change_end,
            new_end_byte=new_end_byte,
            start_point=start_point,
            old_end_point=old_end_point,
            new_end_point=new_end_point
        )
    
    def update_tree(
        self,
        old_tree: Any,
        edit: IncrementalEdit,
        new_source: str,
        language: Optional[str] = None
    ) -> Any:
        """
        Update an existing parse tree with incremental changes.
        
        This method leverages Tree-sitter's incremental parsing capabilities
        to efficiently update a parse tree when code changes occur. Only the
        affected portions of the tree are re-parsed, significantly improving
        performance for large files with small edits.
        
        Args:
            old_tree: The previous Tree-sitter tree to be updated
            edit: An IncrementalEdit object containing the change information with:
                  - start_byte: Starting byte position of the edit
                  - old_end_byte: Ending byte position in the old source
                  - new_end_byte: Ending byte position in the new source
                  - start_point: Starting (row, col) position of the edit
                  - old_end_point: Ending (row, col) position in the old source
                  - new_end_point: Ending (row, col) position in the new source
            new_source: The updated source code string after the edit
            language: Optional language for parser selection (uses cached if not provided)
        
        Returns:
            Tree: A new Tree-sitter Tree object representing the updated source code
            
        Example:
            >>> parser = TreeSitterParser()
            >>> # Initial parse
            >>> old_tree = parser._get_parser('python').parse(b'def foo(): pass')
            >>> # Create edit (adding a newline and new function)
            >>> edit = parser.compute_edit(
            ...     'def foo(): pass',
            ...     'def foo(): pass\\ndef bar(): pass',
            ...     15, 15, 17
            ... )
            >>> # Update tree incrementally
            >>> new_tree = parser.update_tree(old_tree, edit, 'def foo(): pass\\ndef bar(): pass')
        """
        if not TREE_SITTER_AVAILABLE:
            logger.warning("Tree-sitter not available for incremental parsing")
            return None
        
        if old_tree is None:
            logger.warning("No old tree provided, performing full parse")
            parser = self._get_parser(language) if language else None
            if parser:
                return parser.parse(new_source.encode('utf-8'))
            return None
        
        try:
            # Apply the edit to the old tree
            old_tree.edit(
                start_byte=edit.start_byte,
                old_end_byte=edit.old_end_byte,
                new_end_byte=edit.new_end_byte,
                start_point=edit.start_point,
                old_end_point=edit.old_end_point,
                new_end_point=edit.new_end_point
            )
            
            # Get the appropriate parser
            # If language is provided, use that; otherwise try to find cached parser
            parser = None
            if language:
                parser = self._get_parser(language)
            else:
                # Try to find a parser that was used for this tree
                for lang, p in self._parsers.items():
                    parser = p
                    break
            
            if not parser:
                logger.error("No parser available for incremental update")
                return None
            
            # Parse the new source with the edited old tree as context
            new_tree = parser.parse(new_source.encode('utf-8'), old_tree)
            
            logger.debug("Incremental tree update completed successfully")
            return new_tree
            
        except Exception as e:
            logger.error(f"Failed to update tree incrementally: {e}")
            # Fall back to full parse
            if language:
                parser = self._get_parser(language)
                if parser:
                    return parser.parse(new_source.encode('utf-8'))
            return None
    
    def _extract_with_query(
        self,
        tree: Any,
        language: str
    ) -> List[Symbol]:
        """
        Extract symbols using tree-sitter queries from query files.
        
        This method loads language-specific query patterns from .scm files
        in the queries/ directory and uses them to extract symbols from
        the parsed tree. Query-based extraction is more maintainable and
        precise than manual AST traversal.
        
        Args:
            tree: Parsed tree-sitter tree object
            language: Programming language identifier (e.g., 'python', 'typescript', 'javascript')
            
        Returns:
            List of Symbol objects extracted from the tree using queries
            
        Note:
            Query files should be located at:
            src/indexing/queries/{language}.scm
        """
        if not TREE_SITTER_AVAILABLE or not tree:
            return []
        
        # Get the language object for querying
        lang_obj = self._get_language(language)
        if not lang_obj:
            logger.warning(f"Language object not available for {language}")
            return []
        
        # Try to load query from file
        query_path = Path(__file__).parent / "queries" / f"{language}.scm"
        
        if not query_path.exists():
            logger.debug(f"Query file not found: {query_path}")
            return []
        
        try:
            query_text = query_path.read_text(encoding='utf-8')
            query = lang_obj.query(query_text)
        except Exception as e:
            logger.warning(f"Failed to compile query from {query_path}: {e}")
            return []
        
        # Execute query and collect captures
        symbols = []
        try:
            captures = query.captures(tree.root_node)
            
            # Process captures and convert to symbols
            for node, capture_name in captures:
                symbol = self._capture_to_symbol(node, capture_name, language)
                if symbol:
                    symbols.append(symbol)
            
        except Exception as e:
            logger.warning(f"Query execution failed for {language}: {e}")
        
        return symbols
    
    def _capture_to_symbol(
        self,
        node: Any,
        capture_name: str,
        language: str,
        file_path: Optional[str] = None
    ) -> Optional[Symbol]:
        """
        Convert a query capture to a Symbol object.
        
        Args:
            node: The captured tree-sitter node
            capture_name: The name of the capture (e.g., "function.name")
            language: Programming language
            file_path: Optional file path for the symbol
            
        Returns:
            Symbol object or None if capture is not a symbol definition
        """
        # Only process definition captures (not names, params, etc.)
        if not any(x in capture_name for x in ['.definition', '.declaration', '.statement']):
            return None
        
        # Determine symbol type from capture name
        symbol_type = SymbolType.VARIABLE  # default
        
        if 'function' in capture_name or 'method' in capture_name:
            symbol_type = SymbolType.FUNCTION if 'method' not in capture_name else SymbolType.METHOD
        elif 'class' in capture_name:
            symbol_type = SymbolType.CLASS
        elif 'interface' in capture_name:
            symbol_type = SymbolType.INTERFACE
        elif 'type_alias' in capture_name or 'type' in capture_name:
            symbol_type = SymbolType.TYPE_ALIAS
        elif 'enum' in capture_name:
            symbol_type = SymbolType.ENUM
        elif 'const' in capture_name:
            symbol_type = SymbolType.CONSTANT
        elif 'import' in capture_name:
            symbol_type = SymbolType.IMPORT
        elif 'property' in capture_name or 'field' in capture_name:
            symbol_type = SymbolType.PROPERTY
        
        # Get the name from the node or its children
        name = self._get_symbol_name(node, language)
        if not name:
            return None
        
        # Build the symbol
        return Symbol(
            id=f"{file_path or 'unknown'}:{node.start_point[0] + 1}:{name}",
            name=name,
            type=symbol_type,
            scope=self._determine_scope(node, capture_name),
            range=Range(
                start=Position(line=node.start_point[0] + 1, column=node.start_point[1]),
                end=Position(line=node.end_point[0] + 1, column=node.end_point[1])
            ),
            file=file_path,
            docstring=self._extract_docstring(node, language),
            signature=self._extract_signature(node, language)
        )
    
    def _get_symbol_name(self, node: Any, language: str) -> Optional[str]:
        """Extract the name from a symbol definition node."""
        if not node:
            return None
        
        # Try to find a name child node
        name_types = ['identifier', 'property_identifier', 'type_identifier', 'name']
        
        for child in node.children:
            if child.type in name_types:
                return child.text.decode('utf-8') if hasattr(child.text, 'decode') else str(child.text)
            
            # Check for named children
            if hasattr(node, 'child_by_field_name'):
                name_node = node.child_by_field_name('name')
                if name_node:
                    return name_node.text.decode('utf-8') if hasattr(name_node.text, 'decode') else str(name_node.text)
        
        return None
    
    def _determine_scope(self, node: Any, capture_name: str) -> str:
        """Determine the scope of a symbol based on context."""
        if 'export' in capture_name:
            return 'export'
        elif 'private' in capture_name:
            return 'private'
        elif 'static' in capture_name:
            return 'static'
        elif 'public' in capture_name:
            return 'public'
        return 'local'
    
    def _extract_docstring(self, node: Any, language: str) -> Optional[str]:
        """Extract docstring from a definition node."""
        if not node or not node.children:
            return None
        
        # Look for string or comment nodes at the beginning of the body
        for child in node.children:
            if child.type in ['block', 'statement_block', 'class_body']:
                for body_child in child.children:
                    if body_child.type in ['string', 'expression_statement']:
                        # Check for string in expression_statement
                        if body_child.type == 'expression_statement':
                            for expr_child in body_child.children:
                                if expr_child.type == 'string':
                                    text = expr_child.text.decode('utf-8') if hasattr(expr_child.text, 'decode') else str(expr_child.text)
                                    # Remove quotes
                                    return text.strip('\'"')
                        else:
                            text = body_child.text.decode('utf-8') if hasattr(body_child.text, 'decode') else str(body_child.text)
                            return text.strip('\'"')
                    break  # Only check first statement
        
        return None
    
    def _extract_signature(self, node: Any, language: str) -> Optional[str]:
        """Extract function/method signature from a definition node."""
        if not node:
            return None
        
        # Look for parameters
        params_types = ['parameters', 'formal_parameters', 'parameter_list']
        
        for child in node.children:
            if child.type in params_types:
                params_text = child.text.decode('utf-8') if hasattr(child.text, 'decode') else str(child.text)
                return params_text
        
        # Try field access
        if hasattr(node, 'child_by_field_name'):
            params = node.child_by_field_name('parameters')
            if params:
                return params.text.decode('utf-8') if hasattr(params.text, 'decode') else str(params.text)
        
        return None
    
    # ============ Query-Based Symbol Extraction ============
    
    def _extract_symbols_with_query(
        self, 
        root: Node, 
        file_path: str, 
        language: str
    ) -> List[Symbol]:
        """
        Extract symbols using Tree-sitter query language.
        
        This is more precise and maintainable than manual AST traversal.
        The query captures specific patterns defined in SYMBOL_QUERIES.
        
        Args:
            root: Root node of the parse tree
            file_path: Path to the source file
            language: Programming language
            
        Returns:
            List of extracted symbols
        """
        query = self._get_or_create_query(language, 'symbol')
        if not query:
            return []
        
        symbols = []
        captures = self._execute_query(query, root)
        
        # Group captures by pattern
        pattern_captures: Dict[int, Dict[str, QueryCapture]] = {}
        for capture in captures:
            idx = capture.pattern_index
            if idx not in pattern_captures:
                pattern_captures[idx] = {}
            pattern_captures[idx][capture.name] = capture
        
        # Process grouped captures
        for pattern_idx, capture_group in pattern_captures.items():
            symbol = self._captures_to_symbol(capture_group, file_path, language)
            if symbol:
                symbols.append(symbol)
        
        return symbols
    
    def _captures_to_symbol(
        self, 
        captures: Dict[str, QueryCapture], 
        file_path: str,
        language: str
    ) -> Optional[Symbol]:
        """Convert query captures to a Symbol."""
        # Determine symbol type from capture names
        symbol_type = None
        name_capture = None
        def_capture = None
        
        for name, capture in captures.items():
            if name.endswith('.name'):
                name_capture = capture
            elif name.endswith('.def'):
                def_capture = capture
            
            # Determine type from capture name prefix
            prefix = name.split('.')[0]
            if prefix in ('function', 'async_function', 'arrow_function', 'generator'):
                symbol_type = SymbolType.FUNCTION
            elif prefix in ('class', 'class_inherit', 'class_extends'):
                symbol_type = SymbolType.CLASS
            elif prefix in ('method',):
                symbol_type = SymbolType.METHOD
            elif prefix in ('interface',):
                symbol_type = SymbolType.INTERFACE
            elif prefix in ('type', 'type_alias'):
                symbol_type = SymbolType.TYPE_ALIAS
            elif prefix in ('enum',):
                symbol_type = SymbolType.ENUM
            elif prefix in ('struct',):
                symbol_type = SymbolType.CLASS  # Treat Go struct as class
            elif prefix in ('variable',):
                symbol_type = SymbolType.VARIABLE
            elif prefix in ('lambda',):
                symbol_type = SymbolType.FUNCTION
        
        if not name_capture or not symbol_type:
            return None
        
        # Use def_capture for range if available, otherwise use name_capture
        range_capture = def_capture or name_capture
        
        # Determine scope
        scope = "local"
        if 'exported_function' in [c.split('.')[0] for c in captures.keys()]:
            scope = "export"
        elif 'exported_class' in [c.split('.')[0] for c in captures.keys()]:
            scope = "export"
        
        return Symbol(
            id=Symbol.create_id(file_path, name_capture.start_line, name_capture.text),
            name=name_capture.text,
            type=symbol_type,
            scope=scope,
            range=Range(
                start=Position(line=range_capture.start_line, column=range_capture.start_column),
                end=Position(line=range_capture.end_line, column=range_capture.end_column)
            ),
            file=file_path
        )
    
    def _execute_query(self, query: Any, root: Node) -> List[QueryCapture]:
        """
        Execute a Tree-sitter query and return captures.
        
        Args:
            query: Compiled Tree-sitter Query
            root: Root node to query against
            
        Returns:
            List of QueryCapture results
        """
        captures = []
        
        try:
            # Execute the query
            matches = query.captures(root)
            
            for node, capture_name in matches:
                text = node.text.decode() if hasattr(node.text, 'decode') else str(node.text)
                captures.append(QueryCapture(
                    node=node,
                    name=capture_name,
                    text=text,
                    start_line=node.start_point[0] + 1,
                    start_column=node.start_point[1],
                    end_line=node.end_point[0] + 1,
                    end_column=node.end_point[1],
                    pattern_index=getattr(node, 'pattern_index', 0)
                ))
        except Exception as e:
            logger.warning(f"Query execution failed: {e}")
        
        return captures
    
    def run_custom_query(
        self, 
        file_path: str, 
        query_string: str,
        language: Optional[str] = None
    ) -> List[QueryCapture]:
        """
        Run a custom S-expression query against a file.
        
        Allows users to define their own query patterns for specific
        code analysis tasks.
        
        Args:
            file_path: Path to the source file
            query_string: S-expression query string
            language: Language (auto-detected if not provided)
            
        Returns:
            List of query captures
            
        Example:
            # Find all function calls named 'print'
            captures = parser.run_custom_query(
                "test.py",
                '(call function: (identifier) @fn (#eq? @fn "print"))'
            )
        """
        if not language:
            language = self.detect_language(file_path)
        
        if not language:
            logger.error(f"Could not detect language for {file_path}")
            return []
        
        lang_obj = self._get_language(language)
        if not lang_obj:
            return []
        
        # Parse the file
        parser = self._get_parser(language)
        if not parser:
            return []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            logger.error(f"Failed to read file: {e}")
            return []
        
        tree = parser.parse(content.encode())
        
        # Compile and run the custom query
        try:
            query = lang_obj.query(query_string)
            return self._execute_query(query, tree.root_node)
        except Exception as e:
            logger.error(f"Custom query failed: {e}")
            return []
    
    # ============ Error Recovery ============
    
    def _extract_errors(
        self, 
        root: Node, 
        content: str, 
        file_path: str
    ) -> List[ParseError]:
        """
        Extract detailed error information from parse tree.
        
        Tree-sitter is error-tolerant and produces partial trees even with
        syntax errors. This method identifies error nodes and provides
        detailed diagnostics and recovery suggestions.
        
        Args:
            root: Root node of the parse tree
            content: Original source content
            file_path: Path for context
            
        Returns:
            List of ParseError with detailed information
        """
        errors = []
        lines = content.split('\n')
        
        def visit(node: Node):
            # Check for error nodes
            if node.type == 'ERROR' or node.is_missing:
                error = self._create_parse_error(node, lines, file_path)
                if error:
                    errors.append(error)
            
            # Also check for MISSING nodes
            if hasattr(node, 'is_missing') and node.is_missing:
                errors.append(ParseError(
                    line=node.start_point[0] + 1,
                    column=node.start_point[1],
                    end_line=node.end_point[0] + 1,
                    end_column=node.end_point[1],
                    message=f"Missing expected: {node.type}",
                    node_type="MISSING",
                    recovery_suggestion=f"Add missing {node.type}"
                ))
            
            for child in node.children:
                visit(child)
        
        visit(root)
        return errors
    
    def _create_parse_error(
        self, 
        node: Node, 
        lines: List[str], 
        file_path: str
    ) -> Optional[ParseError]:
        """Create a detailed ParseError from an error node."""
        start_line = node.start_point[0]
        start_col = node.start_point[1]
        end_line = node.end_point[0]
        end_col = node.end_point[1]
        
        # Get context (surrounding lines)
        context_start = max(0, start_line - 1)
        context_end = min(len(lines), end_line + 2)
        context = '\n'.join(lines[context_start:context_end])
        
        # Generate recovery suggestion based on error type
        suggestion = self._suggest_recovery(node, lines, start_line, start_col)
        
        # Get the error text
        error_text = node.text.decode() if hasattr(node.text, 'decode') else str(node.text)
        
        return ParseError(
            line=start_line + 1,
            column=start_col,
            end_line=end_line + 1,
            end_column=end_col,
            message=f"Syntax error: unexpected '{error_text[:50]}...' " if len(error_text) > 50 else f"Syntax error: unexpected '{error_text}'",
            node_type=node.type,
            context=context,
            recovery_suggestion=suggestion
        )
    
    def _suggest_recovery(
        self, 
        node: Node, 
        lines: List[str], 
        line_num: int, 
        col: int
    ) -> Optional[str]:
        """Generate a recovery suggestion for a parse error."""
        if line_num >= len(lines):
            return None
        
        line = lines[line_num]
        
        # Check for common errors
        # Unclosed brackets
        open_parens = line.count('(') - line.count(')')
        open_brackets = line.count('[') - line.count(']')
        open_braces = line.count('{') - line.count('}')
        
        if open_parens > 0:
            return "Missing closing parenthesis ')'"
        if open_parens < 0:
            return "Extra closing parenthesis ')'"
        if open_brackets > 0:
            return "Missing closing bracket ']'"
        if open_braces > 0:
            return "Missing closing brace '}'"
        
        # Check for missing colons (Python)
        if line.strip().startswith(('def ', 'class ', 'if ', 'for ', 'while ', 'with ', 'try:', 'except', 'elif ', 'else')):
            if not line.rstrip().endswith(':'):
                return "Missing colon ':' at end of statement"
        
        # Check for missing semicolons (JS/TS)
        if line.strip() and not line.rstrip().endswith((';', '{', '}')):
            parent = node.parent
            if parent and 'statement' in parent.type:
                return "Consider adding semicolon ';'"
        
        return None
    
    def parse_with_error_recovery(
        self, 
        file_path: str, 
        language: Optional[str] = None
    ) -> Tuple[FileParseResult, List[ParseError]]:
        """
        Parse a file with enhanced error recovery.
        
        Returns both the parse result and detailed error information.
        Unlike regular parse_file, this provides recovery suggestions
        for any syntax errors found.
        
        Args:
            file_path: Path to the source file
            language: Language (auto-detected if not provided)
            
        Returns:
            Tuple of (FileParseResult, List[ParseError])
        """
        result = self.parse_file(file_path, language)
        
        # If we got a tree, extract detailed errors
        errors = []
        if TREE_SITTER_AVAILABLE:
            parser = self._get_parser(result.language)
            if parser:
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    tree = parser.parse(content.encode())
                    errors = self._extract_errors(tree.root_node, content, file_path)
                except Exception as e:
                    logger.warning(f"Error recovery analysis failed: {e}")
        
        return result, errors
    
    # ============ Syntax Highlighting ============
    
    def get_syntax_highlights(
        self, 
        file_path: str, 
        language: Optional[str] = None
    ) -> List[HighlightToken]:
        """
        Get syntax highlighting tokens for a file.
        
        Uses Tree-sitter queries to identify tokens and their semantic types,
        suitable for syntax highlighting in editors or UI display.
        
        Args:
            file_path: Path to the source file
            language: Language (auto-detected if not provided)
            
        Returns:
            List of HighlightToken with position and type
        """
        if not language:
            language = self.detect_language(file_path)
        
        if not language:
            return []
        
        query = self._get_or_create_query(language, 'highlight')
        if not query:
            return []
        
        parser = self._get_parser(language)
        if not parser:
            return []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception:
            return []
        
        tree = parser.parse(content.encode())
        captures = self._execute_query(query, tree.root_node)
        
        tokens = []
        for capture in captures:
            token_type = self._capture_name_to_highlight_type(capture.name)
            if token_type:
                tokens.append(HighlightToken(
                    start_line=capture.start_line,
                    start_column=capture.start_column,
                    end_line=capture.end_line,
                    end_column=capture.end_column,
                    token_type=token_type,
                    text=capture.text
                ))
        
        return tokens
    
    def _capture_name_to_highlight_type(self, name: str) -> Optional[HighlightTokenType]:
        """Map capture name to highlight token type."""
        mapping = {
            'keyword': HighlightTokenType.KEYWORD,
            'keyword.control': HighlightTokenType.KEYWORD_CONTROL,
            'keyword.function': HighlightTokenType.KEYWORD_FUNCTION,
            'keyword.operator': HighlightTokenType.KEYWORD_OPERATOR,
            'type': HighlightTokenType.TYPE,
            'type.builtin': HighlightTokenType.TYPE_BUILTIN,
            'function': HighlightTokenType.FUNCTION,
            'function.method': HighlightTokenType.FUNCTION_METHOD,
            'function.builtin': HighlightTokenType.FUNCTION_BUILTIN,
            'function.call': HighlightTokenType.FUNCTION,
            'function.method.call': HighlightTokenType.FUNCTION_METHOD,
            'function.decorator': HighlightTokenType.FUNCTION,
            'variable': HighlightTokenType.VARIABLE,
            'variable.parameter': HighlightTokenType.VARIABLE_PARAMETER,
            'variable.builtin': HighlightTokenType.VARIABLE_BUILTIN,
            'constant': HighlightTokenType.CONSTANT,
            'constant.builtin': HighlightTokenType.CONSTANT_BUILTIN,
            'string': HighlightTokenType.STRING,
            'string.special': HighlightTokenType.STRING_SPECIAL,
            'comment': HighlightTokenType.COMMENT,
            'comment.documentation': HighlightTokenType.COMMENT_DOCUMENTATION,
            'number': HighlightTokenType.NUMBER,
            'operator': HighlightTokenType.OPERATOR,
            'punctuation': HighlightTokenType.PUNCTUATION,
            'punctuation.bracket': HighlightTokenType.PUNCTUATION_BRACKET,
            'punctuation.delimiter': HighlightTokenType.PUNCTUATION_DELIMITER,
        }
        return mapping.get(name)
    
    # ============ Code Folding ============
    
    def get_folding_ranges(
        self, 
        file_path: str, 
        language: Optional[str] = None
    ) -> List[FoldingRange]:
        """
        Get code folding ranges for a file.
        
        Identifies foldable code blocks like functions, classes, loops,
        import groups, and multi-line comments.
        
        Args:
            file_path: Path to the source file
            language: Language (auto-detected if not provided)
            
        Returns:
            List of FoldingRange indicating foldable regions
        """
        if not language:
            language = self.detect_language(file_path)
        
        if not language:
            return []
        
        query = self._get_or_create_query(language, 'folding')
        if not query:
            # Fall back to basic folding detection
            return self._get_basic_folding_ranges(file_path, language)
        
        parser = self._get_parser(language)
        if not parser:
            return []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception:
            return []
        
        tree = parser.parse(content.encode())
        captures = self._execute_query(query, tree.root_node)
        
        ranges = []
        for capture in captures:
            # Only include multi-line ranges
            if capture.end_line > capture.start_line:
                kind = capture.name.split('.')[1] if '.' in capture.name else "region"
                collapsed_text = self._get_collapsed_text(capture, kind)
                
                ranges.append(FoldingRange(
                    start_line=capture.start_line,
                    end_line=capture.end_line,
                    kind=kind,
                    collapsed_text=collapsed_text
                ))
        
        return ranges
    
    def _get_collapsed_text(self, capture: QueryCapture, kind: str) -> str:
        """Generate collapsed text hint for a folding range."""
        if kind == 'function':
            return "..."
        elif kind == 'class':
            return "..."
        elif kind == 'imports':
            return "imports..."
        elif kind == 'comment':
            return "/* ... */"
        elif kind == 'docstring':
            return '"""..."""'
        elif kind == 'object':
            return "{...}"
        elif kind == 'array':
            return "[...]"
        return "..."
    
    def _get_basic_folding_ranges(
        self, 
        file_path: str, 
        language: str
    ) -> List[FoldingRange]:
        """Basic folding detection without queries."""
        ranges = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
        except Exception:
            return []
        
        # Track bracket-based folding
        brace_stack = []  # [(line, char)]
        
        for i, line in enumerate(lines, 1):
            for char in line:
                if char == '{':
                    brace_stack.append(i)
                elif char == '}' and brace_stack:
                    start = brace_stack.pop()
                    if i > start:
                        ranges.append(FoldingRange(
                            start_line=start,
                            end_line=i,
                            kind="region"
                        ))
        
        # For Python, detect indentation-based blocks
        if language == 'python':
            indent_stack = []  # [(line, indent_level)]
            
            for i, line in enumerate(lines, 1):
                stripped = line.lstrip()
                if not stripped or stripped.startswith('#'):
                    continue
                
                indent = len(line) - len(stripped)
                
                # Pop completed blocks
                while indent_stack and indent_stack[-1][1] >= indent:
                    start_line, _ = indent_stack.pop()
                    if i - 1 > start_line:
                        ranges.append(FoldingRange(
                            start_line=start_line,
                            end_line=i - 1,
                            kind="region"
                        ))
                
                # Start new block
                if stripped.endswith(':'):
                    indent_stack.append((i, indent))
        
        return ranges

    def _load_language(self, language: str) -> Optional[Language]:
        """Load a tree-sitter language."""
        try:
            # Try using tree_sitter_languages package
            import tree_sitter_languages
            return tree_sitter_languages.get_language(language)
        except ImportError:
            pass
        
        # Fallback: try loading from individual packages
        try:
            if language == "python":
                import tree_sitter_python
                return Language(tree_sitter_python.language())
            elif language == "typescript":
                import tree_sitter_typescript
                return Language(tree_sitter_typescript.language_typescript())
            elif language == "javascript":
                import tree_sitter_javascript
                return Language(tree_sitter_javascript.language())
            elif language == "go":
                import tree_sitter_go
                return Language(tree_sitter_go.language())
        except ImportError as e:
            print(f"Language package not found for {language}: {e}")
        
        return None
    
    def detect_language(self, file_path: str) -> Optional[str]:
        """Detect language from file extension."""
        ext = Path(file_path).suffix.lower()
        return EXTENSION_TO_LANGUAGE.get(ext)
    
    def parse_file(self, file_path: str, language: Optional[str] = None) -> FileParseResult:
        """
        Parse a single source file.
        
        Args:
            file_path: Path to the source file
            language: Language to use (auto-detected if not provided)
            
        Returns:
            FileParseResult with symbols, imports, and exports
        """
        start_time = time.time()
        
        # Read file content
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            return FileParseResult(
                file=file_path,
                hash="",
                language=language or "unknown",
                errors=[f"Failed to read file: {e}"]
            )
        
        # Compute file hash
        file_hash = hashlib.sha256(content.encode()).hexdigest()
        
        # Check cache
        if self.cache_enabled and file_hash in self._tree_cache:
            cached = self._tree_cache[file_hash]
            return FileParseResult(
                file=file_path,
                hash=file_hash,
                language=language or self.detect_language(file_path) or "unknown",
                symbols=cached.symbols,
                imports=cached.imports,
                exports=cached.exports,
                node_count=0,  # Not tracked for cached
                parse_time_ms=0
            )
        
        # Detect language
        if not language:
            language = self.detect_language(file_path)
        
        if not language:
            return FileParseResult(
                file=file_path,
                hash=file_hash,
                language="unknown",
                errors=["Could not detect language"]
            )
        
        # Parse with tree-sitter
        parser = self._get_parser(language)
        
        if parser and TREE_SITTER_AVAILABLE:
            result = self._parse_with_tree_sitter(
                file_path, content, file_hash, language, parser
            )
        else:
            # Fallback: simple regex-based parsing
            result = self._parse_fallback(file_path, content, file_hash, language)
        
        result.parse_time_ms = (time.time() - start_time) * 1000
        
        # Cache result
        if self.cache_enabled and not result.errors:
            self._tree_cache[file_hash] = CachedTree(
                tree=None,
                symbols=result.symbols,
                imports=result.imports,
                exports=result.exports,
                timestamp=time.time()
            )
        
        return result
    
    def _parse_with_tree_sitter(
        self, 
        file_path: str, 
        content: str, 
        file_hash: str, 
        language: str,
        parser: Parser
    ) -> FileParseResult:
        """Parse using Tree-sitter."""
        try:
            tree = parser.parse(content.encode())
            root = tree.root_node
            
            # Extract symbols
            symbols = self._extract_symbols(root, file_path, language)
            
            # Extract imports
            imports = self._extract_imports(root, language)
            
            # Extract exports
            exports = self._extract_exports(root, language)
            
            return FileParseResult(
                file=file_path,
                hash=file_hash,
                language=language,
                symbols=symbols,
                imports=imports,
                exports=exports,
                node_count=self._count_nodes(root)
            )
        except Exception as e:
            return FileParseResult(
                file=file_path,
                hash=file_hash,
                language=language,
                errors=[f"Tree-sitter parse error: {e}"]
            )
    
    def _extract_symbols(self, root: Node, file_path: str, language: str) -> List[Symbol]:
        """Extract symbols from AST."""
        symbols = []
        type_map = SYMBOL_NODE_TYPES.get(language, {})
        
        def visit(node: Node, parent_symbol: Optional[str] = None):
            node_type = node.type
            
            if node_type in type_map:
                symbol = self._node_to_symbol(
                    node, file_path, type_map[node_type], language, parent_symbol
                )
                if symbol:
                    symbols.append(symbol)
                    # For classes, visit children with this as parent
                    if symbol.type == SymbolType.CLASS:
                        for child in node.children:
                            visit(child, symbol.id)
                        return
            
            # Continue visiting children
            for child in node.children:
                visit(child, parent_symbol)
        
        visit(root)
        return symbols
    
    def _node_to_symbol(
        self, 
        node: Node, 
        file_path: str, 
        symbol_type: SymbolType,
        language: str,
        parent: Optional[str] = None
    ) -> Optional[Symbol]:
        """Convert AST node to Symbol."""
        name = self._get_symbol_name(node, language)
        if not name:
            return None
        
        # Get position
        start_pos = Position(
            line=node.start_point[0] + 1,
            column=node.start_point[1]
        )
        end_pos = Position(
            line=node.end_point[0] + 1,
            column=node.end_point[1]
        )
        
        # Check if exported
        scope = self._get_scope(node, language)
        
        # Extract docstring
        docstring = self._extract_docstring(node, language)
        
        return Symbol(
            id=Symbol.create_id(file_path, start_pos.line, name),
            name=name,
            type=symbol_type,
            scope=scope,
            range=Range(start=start_pos, end=end_pos),
            file=file_path,
            docstring=docstring,
            parent=parent
        )
    
    def _get_symbol_name(self, node: Node, language: str) -> Optional[str]:
        """Extract symbol name from node."""
        # Try common name fields
        name_node = node.child_by_field_name("name")
        if name_node:
            return name_node.text.decode() if hasattr(name_node.text, 'decode') else name_node.text
        
        # TypeScript/JS variable declarator
        if node.type == "variable_declarator":
            for child in node.children:
                if child.type == "identifier":
                    return child.text.decode() if hasattr(child.text, 'decode') else child.text
        
        # Method definition
        if node.type == "method_definition":
            for child in node.children:
                if child.type in ("property_identifier", "identifier"):
                    return child.text.decode() if hasattr(child.text, 'decode') else child.text
        
        return None
    
    def _get_scope(self, node: Node, language: str) -> str:
        """Determine if symbol is exported or local."""
        # Check parent for export statement
        parent = node.parent
        while parent:
            if parent.type in ("export_statement", "export_declaration"):
                return "export"
            if parent.type == "program":
                break
            parent = parent.parent
        
        # Python: check for __all__ or function-level definition
        if language == "python":
            parent = node.parent
            if parent and parent.type == "module":
                return "export"  # Top-level in Python is effectively exported
        
        return "local"
    
    def _extract_docstring(self, node: Node, language: str) -> Optional[str]:
        """Extract docstring or JSDoc from node."""
        if language == "python":
            # Look for string as first statement in body
            body = node.child_by_field_name("body")
            if body and body.children:
                first = body.children[0]
                if first.type == "expression_statement":
                    expr = first.children[0] if first.children else None
                    if expr and expr.type == "string":
                        text = expr.text.decode() if hasattr(expr.text, 'decode') else expr.text
                        # Clean up docstring
                        return text.strip('"""').strip("'''").strip()
        
        elif language in ("typescript", "javascript"):
            # Look for preceding comment
            prev_sibling = node.prev_sibling
            if prev_sibling and prev_sibling.type == "comment":
                text = prev_sibling.text.decode() if hasattr(prev_sibling.text, 'decode') else prev_sibling.text
                # Clean up JSDoc
                if text.startswith("/**"):
                    return text.strip("/*").strip("*/").strip()
        
        return None
    
    def _extract_imports(self, root: Node, language: str) -> List[ImportInfo]:
        """Extract import statements."""
        imports = []
        
        def visit(node: Node):
            if language == "python":
                if node.type == "import_statement":
                    imports.append(self._parse_python_import(node))
                elif node.type == "import_from_statement":
                    imports.append(self._parse_python_from_import(node))
            elif language in ("typescript", "javascript"):
                if node.type == "import_statement":
                    imports.append(self._parse_js_import(node))
            elif language == "go":
                if node.type == "import_declaration":
                    imports.extend(self._parse_go_import(node))
            
            for child in node.children:
                visit(child)
        
        visit(root)
        return [i for i in imports if i]  # Filter None
    
    def _parse_python_import(self, node: Node) -> Optional[ImportInfo]:
        """Parse Python import statement."""
        try:
            # import foo, bar
            names = []
            for child in node.children:
                if child.type == "dotted_name":
                    names.append(child.text.decode() if hasattr(child.text, 'decode') else child.text)
            if names:
                return ImportInfo(
                    module=names[0],
                    names=names[1:] if len(names) > 1 else [],
                    line=node.start_point[0] + 1
                )
        except:
            pass
        return None
    
    def _parse_python_from_import(self, node: Node) -> Optional[ImportInfo]:
        """Parse Python from ... import statement."""
        try:
            module = None
            names = []
            for child in node.children:
                if child.type == "dotted_name" and module is None:
                    module = child.text.decode() if hasattr(child.text, 'decode') else child.text
                elif child.type == "import_from_clause":
                    for name_child in child.children:
                        if name_child.type == "identifier":
                            names.append(name_child.text.decode() if hasattr(name_child.text, 'decode') else name_child.text)
            if module:
                return ImportInfo(
                    module=module,
                    names=names,
                    line=node.start_point[0] + 1
                )
        except:
            pass
        return None
    
    def _parse_js_import(self, node: Node) -> Optional[ImportInfo]:
        """Parse JavaScript/TypeScript import statement."""
        try:
            module = None
            names = []
            is_default = False
            
            for child in node.children:
                if child.type == "string":
                    text = child.text.decode() if hasattr(child.text, 'decode') else child.text
                    module = text.strip("'\"")
                elif child.type == "import_clause":
                    for clause_child in child.children:
                        if clause_child.type == "identifier":
                            names.append(clause_child.text.decode() if hasattr(clause_child.text, 'decode') else clause_child.text)
                            is_default = True
                        elif clause_child.type == "named_imports":
                            for spec in clause_child.children:
                                if spec.type == "import_specifier":
                                    for id_node in spec.children:
                                        if id_node.type == "identifier":
                                            names.append(id_node.text.decode() if hasattr(id_node.text, 'decode') else id_node.text)
                                            break
            
            if module:
                return ImportInfo(
                    module=module,
                    names=names,
                    is_default=is_default,
                    line=node.start_point[0] + 1
                )
        except:
            pass
        return None
    
    def _parse_go_import(self, node: Node) -> List[ImportInfo]:
        """Parse Go import declaration."""
        imports = []
        try:
            for child in node.children:
                if child.type == "import_spec_list":
                    for spec in child.children:
                        if spec.type == "import_spec":
                            for path in spec.children:
                                if path.type == "interpreted_string_literal":
                                    text = path.text.decode() if hasattr(path.text, 'decode') else path.text
                                    imports.append(ImportInfo(
                                        module=text.strip('"'),
                                        line=spec.start_point[0] + 1
                                    ))
        except:
            pass
        return imports
    
    def _extract_exports(self, root: Node, language: str) -> List[ExportInfo]:
        """Extract export statements."""
        exports = []
        
        def visit(node: Node):
            if language in ("typescript", "javascript"):
                if node.type in ("export_statement", "export_declaration"):
                    export = self._parse_js_export(node)
                    if export:
                        exports.append(export)
            
            for child in node.children:
                visit(child)
        
        visit(root)
        return exports
    
    def _parse_js_export(self, node: Node) -> Optional[ExportInfo]:
        """Parse JavaScript/TypeScript export statement."""
        try:
            is_default = False
            name = None
            
            for child in node.children:
                if child.type == "default":
                    is_default = True
                elif child.type in ("function_declaration", "class_declaration"):
                    name_node = child.child_by_field_name("name")
                    if name_node:
                        name = name_node.text.decode() if hasattr(name_node.text, 'decode') else name_node.text
                elif child.type == "lexical_declaration":
                    for decl in child.children:
                        if decl.type == "variable_declarator":
                            for id_node in decl.children:
                                if id_node.type == "identifier":
                                    name = id_node.text.decode() if hasattr(id_node.text, 'decode') else id_node.text
                                    break
            
            if name:
                return ExportInfo(
                    name=name,
                    is_default=is_default,
                    line=node.start_point[0] + 1
                )
        except:
            pass
        return None
    
    def _count_nodes(self, node: Node) -> int:
        """Count total nodes in AST."""
        count = 1
        for child in node.children:
            count += self._count_nodes(child)
        return count
    
    def _parse_fallback(
        self, 
        file_path: str, 
        content: str, 
        file_hash: str, 
        language: str
    ) -> FileParseResult:
        """
        Fallback parsing using regex when Tree-sitter is unavailable.
        Provides basic symbol extraction.
        """
        import re
        
        symbols = []
        imports = []
        lines = content.split('\n')
        
        if language == "python":
            # Match function definitions
            func_pattern = re.compile(r'^(\s*)def\s+(\w+)\s*\(')
            class_pattern = re.compile(r'^(\s*)class\s+(\w+)')
            import_pattern = re.compile(r'^(?:from\s+(\S+)\s+)?import\s+(.+)')
            
            for i, line in enumerate(lines):
                # Functions
                match = func_pattern.match(line)
                if match:
                    symbols.append(Symbol(
                        id=Symbol.create_id(file_path, i + 1, match.group(2)),
                        name=match.group(2),
                        type=SymbolType.FUNCTION,
                        scope="export" if not match.group(1) else "local",
                        range=Range(
                            start=Position(line=i + 1, column=0),
                            end=Position(line=i + 1, column=len(line))
                        ),
                        file=file_path
                    ))
                
                # Classes
                match = class_pattern.match(line)
                if match:
                    symbols.append(Symbol(
                        id=Symbol.create_id(file_path, i + 1, match.group(2)),
                        name=match.group(2),
                        type=SymbolType.CLASS,
                        scope="export",
                        range=Range(
                            start=Position(line=i + 1, column=0),
                            end=Position(line=i + 1, column=len(line))
                        ),
                        file=file_path
                    ))
                
                # Imports
                match = import_pattern.match(line)
                if match:
                    module = match.group(1) or match.group(2).split(',')[0].strip()
                    imports.append(ImportInfo(
                        module=module,
                        line=i + 1
                    ))
        
        elif language in ("typescript", "javascript"):
            func_pattern = re.compile(r'(?:export\s+)?(?:async\s+)?function\s+(\w+)')
            class_pattern = re.compile(r'(?:export\s+)?class\s+(\w+)')
            arrow_pattern = re.compile(r'(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\([^)]*\)\s*=>')
            import_pattern = re.compile(r"import\s+.*\s+from\s+['\"]([^'\"]+)['\"]")
            
            for i, line in enumerate(lines):
                is_export = 'export' in line
                
                for pattern, sym_type in [
                    (func_pattern, SymbolType.FUNCTION),
                    (class_pattern, SymbolType.CLASS),
                    (arrow_pattern, SymbolType.FUNCTION)
                ]:
                    match = pattern.search(line)
                    if match:
                        symbols.append(Symbol(
                            id=Symbol.create_id(file_path, i + 1, match.group(1)),
                            name=match.group(1),
                            type=sym_type,
                            scope="export" if is_export else "local",
                            range=Range(
                                start=Position(line=i + 1, column=0),
                                end=Position(line=i + 1, column=len(line))
                            ),
                            file=file_path
                        ))
                        break
                
                match = import_pattern.match(line)
                if match:
                    imports.append(ImportInfo(
                        module=match.group(1),
                        line=i + 1
                    ))
        
        return FileParseResult(
            file=file_path,
            hash=file_hash,
            language=language,
            symbols=symbols,
            imports=imports,
            node_count=len(lines)
        )
    
    def parse_directory(
        self, 
        dir_path: str, 
        languages: Optional[List[str]] = None,
        exclude_patterns: Optional[List[str]] = None
    ) -> List[FileParseResult]:
        """
        Parse all source files in a directory.
        
        Args:
            dir_path: Directory to scan
            languages: Languages to include (None = all supported)
            exclude_patterns: Glob patterns to exclude
            
        Returns:
            List of FileParseResult for each parsed file
        """
        results = []
        exclude_patterns = exclude_patterns or ["node_modules", ".git", "__pycache__", "venv", ".venv"]
        
        # Collect extensions to look for
        extensions: Set[str] = set()
        if languages:
            for lang in languages:
                extensions.update(LANGUAGE_EXTENSIONS.get(lang, []))
        else:
            for exts in LANGUAGE_EXTENSIONS.values():
                extensions.update(exts)
        
        # Walk directory
        for root, dirs, files in os.walk(dir_path):
            # Apply exclusions
            dirs[:] = [d for d in dirs if not any(p in d for p in exclude_patterns)]
            
            for file in files:
                ext = Path(file).suffix.lower()
                if ext not in extensions:
                    continue
                
                file_path = os.path.join(root, file)
                result = self.parse_file(file_path)
                results.append(result)
        
        return results
    
    def clear_cache(self):
        """Clear the parse cache."""
        self._tree_cache.clear()
    
    def get_cache_stats(self) -> Dict[str, int]:
        """Get cache statistics."""
        return {
            "cached_files": len(self._tree_cache),
            "languages_loaded": len(self._parsers)
        }
