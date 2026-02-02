; ============================================================================
; Python Tree-sitter Queries for Symbol Extraction
; ============================================================================
; This file contains Tree-sitter query patterns for extracting symbols,
; imports, exports, and other code elements from Python source files.
; ============================================================================

; ====================
; FUNCTION DEFINITIONS
; ====================

; Regular function definitions
(function_definition
    name: (identifier) @function.name
    parameters: (parameters) @function.params
    return_type: (type)? @function.return_type
    body: (block) @function.body) @function.definition

; Async function definitions
(function_definition
    "async" @function.async_keyword
    name: (identifier) @async_function.name
    parameters: (parameters) @async_function.params
    return_type: (type)? @async_function.return_type
    body: (block) @async_function.body) @async_function.definition

; Generator functions (contain yield)
(function_definition
    name: (identifier) @generator.name
    body: (block
        (expression_statement
            (yield)))) @generator.definition

; ====================
; CLASS DEFINITIONS
; ====================

; Simple class definition
(class_definition
    name: (identifier) @class.name
    body: (block) @class.body) @class.definition

; Class with base classes (inheritance)
(class_definition
    name: (identifier) @class.name
    superclasses: (argument_list
        (identifier) @class.base)*
    body: (block) @class.body) @class.definition.with_bases

; Dataclass (decorated)
(decorated_definition
    (decorator
        (identifier) @decorator.dataclass
        (#match? @decorator.dataclass "^dataclass$"))
    definition: (class_definition
        name: (identifier) @dataclass.name)) @dataclass.definition

; ====================
; METHOD DEFINITIONS
; ====================

; Instance method (inside class)
(class_definition
    body: (block
        (function_definition
            name: (identifier) @method.name
            parameters: (parameters
                (identifier) @method.self_param)
            body: (block) @method.body) @method.definition))

; Class method
(class_definition
    body: (block
        (decorated_definition
            (decorator
                (identifier) @decorator.classmethod
                (#match? @decorator.classmethod "^classmethod$"))
            definition: (function_definition
                name: (identifier) @classmethod.name)) @classmethod.definition)))

; Static method
(class_definition
    body: (block
        (decorated_definition
            (decorator
                (identifier) @decorator.staticmethod
                (#match? @decorator.staticmethod "^staticmethod$"))
            definition: (function_definition
                name: (identifier) @staticmethod.name)) @staticmethod.definition)))

; Property getter
(class_definition
    body: (block
        (decorated_definition
            (decorator
                (identifier) @decorator.property
                (#match? @decorator.property "^property$"))
            definition: (function_definition
                name: (identifier) @property.name)) @property.definition)))

; Abstract method
(class_definition
    body: (block
        (decorated_definition
            (decorator
                (attribute
                    object: (identifier) @decorator.abc
                    attribute: (identifier) @decorator.abstractmethod
                    (#match? @decorator.abstractmethod "^abstractmethod$")))
            definition: (function_definition
                name: (identifier) @abstractmethod.name)) @abstractmethod.definition)))

; ====================
; DECORATED DEFINITIONS
; ====================

; Generic decorated function
(decorated_definition
    (decorator
        name: (identifier) @decorator.name)
    definition: (function_definition
        name: (identifier) @decorated_function.name)) @decorated_function.definition

; Decorated with call (e.g., @decorator(arg))
(decorated_definition
    (decorator
        (call
            function: (identifier) @decorator_call.name))
    definition: (function_definition
        name: (identifier) @decorated_function_call.name)) @decorated_function_call.definition

; ====================
; VARIABLE DEFINITIONS
; ====================

; Module-level variable assignment
(module
    (expression_statement
        (assignment
            left: (identifier) @variable.name
            right: (_) @variable.value))) @variable.assignment

; Type-annotated variable
(module
    (expression_statement
        (assignment
            left: (identifier) @typed_variable.name
            type: (type) @typed_variable.type
            right: (_) @typed_variable.value))) @typed_variable.assignment

; Constant (UPPER_CASE naming convention)
(module
    (expression_statement
        (assignment
            left: (identifier) @constant.name
            (#match? @constant.name "^[A-Z][A-Z0-9_]*$")
            right: (_) @constant.value))) @constant.assignment

; Multiple assignment (tuple unpacking)
(module
    (expression_statement
        (assignment
            left: (pattern_list
                (identifier) @multi_variable.name)))) @multi_variable.assignment

; ====================
; IMPORT STATEMENTS
; ====================

; Simple import: import foo
(import_statement
    name: (dotted_name) @import.module) @import.statement

; Aliased import: import foo as bar
(import_statement
    name: (aliased_import
        name: (dotted_name) @aliased_import.module
        alias: (identifier) @aliased_import.alias)) @aliased_import.statement

; From import: from foo import bar
(import_from_statement
    module_name: (dotted_name) @from_import.module
    name: (dotted_name) @from_import.name) @from_import.statement

; From import with alias: from foo import bar as baz
(import_from_statement
    module_name: (dotted_name) @from_aliased_import.module
    name: (aliased_import
        name: (dotted_name) @from_aliased_import.name
        alias: (identifier) @from_aliased_import.alias)) @from_aliased_import.statement

; Wildcard import: from foo import *
(import_from_statement
    module_name: (dotted_name) @wildcard_import.module
    (wildcard_import)) @wildcard_import.statement

; ====================
; TYPE DEFINITIONS
; ====================

; Type alias (Python 3.9+ style)
(type_alias_statement
    name: (type) @type_alias.name
    value: (type) @type_alias.value) @type_alias.definition

; TypeVar definition
(assignment
    left: (identifier) @typevar.name
    right: (call
        function: (identifier) @typevar.func
        (#match? @typevar.func "^TypeVar$"))) @typevar.definition

; Protocol class
(class_definition
    name: (identifier) @protocol.name
    superclasses: (argument_list
        (identifier) @protocol.base
        (#match? @protocol.base "^Protocol$"))) @protocol.definition

; ====================
; LAMBDA EXPRESSIONS
; ====================

; Lambda with parameters
(lambda
    parameters: (lambda_parameters
        (identifier) @lambda.param)*
    body: (_) @lambda.body) @lambda.expression

; ====================
; COMPREHENSIONS
; ====================

; List comprehension
(list_comprehension
    body: (_) @list_comp.body
    (for_in_clause
        left: (_) @list_comp.iter_var
        right: (_) @list_comp.iterable)) @list_comp.expression

; Dictionary comprehension
(dictionary_comprehension
    body: (pair
        key: (_) @dict_comp.key
        value: (_) @dict_comp.value)) @dict_comp.expression

; Set comprehension
(set_comprehension
    body: (_) @set_comp.body) @set_comp.expression

; Generator expression
(generator_expression
    body: (_) @gen_expr.body) @gen_expr.expression

; ====================
; EXCEPTION HANDLERS
; ====================

; Custom exception class
(class_definition
    name: (identifier) @exception.name
    superclasses: (argument_list
        (identifier) @exception.base
        (#match? @exception.base "Exception|Error"))) @exception.definition

; ====================
; CONTEXT MANAGERS
; ====================

; With statement
(with_statement
    (with_clause
        (with_item
            value: (_) @with.context_manager
            alias: (identifier)? @with.alias))) @with.statement

; ====================
; DOCSTRINGS
; ====================

; Module docstring
(module
    (expression_statement
        (string) @docstring.module) @docstring.statement)

; Function docstring
(function_definition
    body: (block
        (expression_statement
            (string) @docstring.function)))

; Class docstring
(class_definition
    body: (block
        (expression_statement
            (string) @docstring.class)))

; ====================
; SPECIAL METHODS
; ====================

; __init__ method
(function_definition
    name: (identifier) @init.name
    (#match? @init.name "^__init__$")) @init.definition

; __call__ method
(function_definition
    name: (identifier) @call.name
    (#match? @call.name "^__call__$")) @call.definition

; __str__ / __repr__ methods
(function_definition
    name: (identifier) @repr.name
    (#match? @repr.name "^__(?:str|repr)__$")) @repr.definition

; __enter__ / __exit__ methods (context manager)
(function_definition
    name: (identifier) @context.name
    (#match? @context.name "^__(?:enter|exit)__$")) @context.definition

; __iter__ / __next__ methods (iterator)
(function_definition
    name: (identifier) @iterator.name
    (#match? @iterator.name "^__(?:iter|next)__$")) @iterator.definition
