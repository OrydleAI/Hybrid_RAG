; ============================================================================
; JavaScript Tree-sitter Queries for Symbol Extraction
; ============================================================================
; This file contains Tree-sitter query patterns for extracting symbols,
; imports, exports, and other code elements from JavaScript source files.
; ============================================================================

; ====================
; FUNCTION DECLARATIONS
; ====================

; Regular function declaration
(function_declaration
    name: (identifier) @function.name
    parameters: (formal_parameters) @function.params
    body: (statement_block) @function.body) @function.declaration

; Async function declaration
(function_declaration
    "async" @function.async_keyword
    name: (identifier) @async_function.name
    parameters: (formal_parameters) @async_function.params
    body: (statement_block) @async_function.body) @async_function.declaration

; Generator function declaration
(generator_function_declaration
    name: (identifier) @generator.name
    parameters: (formal_parameters) @generator.params
    body: (statement_block) @generator.body) @generator.declaration

; Async generator function
(generator_function_declaration
    "async" @async_generator.async_keyword
    name: (identifier) @async_generator.name
    parameters: (formal_parameters) @async_generator.params
    body: (statement_block) @async_generator.body) @async_generator.declaration

; ====================
; ARROW FUNCTIONS
; ====================

; Arrow function assigned to const
(lexical_declaration
    "const" @const_arrow.keyword
    (variable_declarator
        name: (identifier) @arrow_function.name
        value: (arrow_function
            parameters: (formal_parameters)? @arrow_function.params
            body: (_) @arrow_function.body))) @arrow_function.declaration

; Arrow function assigned to let
(lexical_declaration
    "let" @let_arrow.keyword
    (variable_declarator
        name: (identifier) @let_arrow_function.name
        value: (arrow_function
            body: (_) @let_arrow_function.body))) @let_arrow_function.declaration

; Async arrow function
(lexical_declaration
    (variable_declarator
        name: (identifier) @async_arrow.name
        value: (arrow_function
            "async" @async_arrow.async_keyword
            body: (_) @async_arrow.body))) @async_arrow.declaration

; Arrow function with implicit return (no braces)
(lexical_declaration
    (variable_declarator
        name: (identifier) @implicit_arrow.name
        value: (arrow_function
            body: (call_expression) @implicit_arrow.return_value))) @implicit_arrow.declaration

; ====================
; CLASS DECLARATIONS
; ====================

; Simple class declaration
(class_declaration
    name: (identifier) @class.name
    body: (class_body) @class.body) @class.declaration

; Class with extends
(class_declaration
    name: (identifier) @class.name
    (class_heritage
        (extends_clause
            value: (identifier) @class.extends))
    body: (class_body) @class.body) @class.declaration.with_extends

; Class expression assigned to variable
(lexical_declaration
    (variable_declarator
        name: (identifier) @class_expr.name
        value: (class
            body: (class_body) @class_expr.body))) @class_expr.declaration

; ====================
; METHOD DEFINITIONS
; ====================

; Instance method
(method_definition
    name: (property_identifier) @method.name
    parameters: (formal_parameters) @method.params
    body: (statement_block) @method.body) @method.definition

; Async method
(method_definition
    "async" @method.async_keyword
    name: (property_identifier) @async_method.name
    parameters: (formal_parameters) @async_method.params
    body: (statement_block) @async_method.body) @async_method.definition

; Static method
(method_definition
    "static" @method.static_keyword
    name: (property_identifier) @static_method.name
    parameters: (formal_parameters) @static_method.params
    body: (statement_block) @static_method.body) @static_method.definition

; Generator method
(method_definition
    "*" @method.generator_marker
    name: (property_identifier) @generator_method.name
    parameters: (formal_parameters) @generator_method.params
    body: (statement_block) @generator_method.body) @generator_method.definition

; Getter method
(method_definition
    "get" @getter.keyword
    name: (property_identifier) @getter.name
    body: (statement_block) @getter.body) @getter.definition

; Setter method
(method_definition
    "set" @setter.keyword
    name: (property_identifier) @setter.name
    parameters: (formal_parameters) @setter.params
    body: (statement_block) @setter.body) @setter.definition

; Constructor
(method_definition
    name: (property_identifier) @constructor.name
    (#match? @constructor.name "^constructor$")
    parameters: (formal_parameters) @constructor.params
    body: (statement_block) @constructor.body) @constructor.definition

; ====================
; VARIABLE DECLARATIONS
; ====================

; const declaration
(lexical_declaration
    "const" @const.keyword
    (variable_declarator
        name: (identifier) @const.name
        value: (_)? @const.value)) @const.declaration

; let declaration
(lexical_declaration
    "let" @let.keyword
    (variable_declarator
        name: (identifier) @let.name
        value: (_)? @let.value)) @let.declaration

; var declaration
(variable_declaration
    (variable_declarator
        name: (identifier) @var.name
        value: (_)? @var.value)) @var.declaration

; Destructuring object
(lexical_declaration
    (variable_declarator
        name: (object_pattern
            (shorthand_property_identifier_pattern) @destructure_obj.property))) @destructure_obj.declaration

; Destructuring array
(lexical_declaration
    (variable_declarator
        name: (array_pattern
            (identifier) @destructure_arr.element))) @destructure_arr.declaration

; ====================
; IMPORT STATEMENTS
; ====================

; Named imports: import { foo, bar } from 'module'
(import_statement
    (import_clause
        (named_imports
            (import_specifier
                name: (identifier) @named_import.name
                alias: (identifier)? @named_import.alias)))
    source: (string) @named_import.source) @named_import.statement

; Default import: import foo from 'module'
(import_statement
    (import_clause
        (identifier) @default_import.name)
    source: (string) @default_import.source) @default_import.statement

; Namespace import: import * as foo from 'module'
(import_statement
    (import_clause
        (namespace_import
            (identifier) @namespace_import.alias))
    source: (string) @namespace_import.source) @namespace_import.statement

; Side-effect import: import 'module'
(import_statement
    source: (string) @side_effect_import.source) @side_effect_import.statement

; Dynamic import
(call_expression
    function: (import) @dynamic_import.keyword
    arguments: (arguments
        (string) @dynamic_import.source)) @dynamic_import.expression

; Require (CommonJS)
(lexical_declaration
    (variable_declarator
        name: (identifier) @require.name
        value: (call_expression
            function: (identifier) @require.func
            (#match? @require.func "^require$")
            arguments: (arguments
                (string) @require.source)))) @require.declaration

; Destructured require
(lexical_declaration
    (variable_declarator
        name: (object_pattern) @require_destructure.pattern
        value: (call_expression
            function: (identifier) @require_destructure.func
            (#match? @require_destructure.func "^require$")))) @require_destructure.declaration

; ====================
; EXPORT STATEMENTS
; ====================

; Named export
(export_statement
    (export_clause
        (export_specifier
            name: (identifier) @named_export.name
            alias: (identifier)? @named_export.alias))) @named_export.statement

; Default export
(export_statement
    "default" @default_export.keyword
    value: (_) @default_export.value) @default_export.statement

; Export declaration (function)
(export_statement
    declaration: (function_declaration
        name: (identifier) @exported_function.name)) @exported_function.statement

; Export declaration (class)
(export_statement
    declaration: (class_declaration
        name: (identifier) @exported_class.name)) @exported_class.statement

; Export declaration (variable)
(export_statement
    declaration: (lexical_declaration
        (variable_declarator
            name: (identifier) @exported_variable.name))) @exported_variable.statement

; Re-export all: export * from 'module'
(export_statement
    "*" @reexport_all.wildcard
    source: (string) @reexport_all.source) @reexport_all.statement

; Re-export named
(export_statement
    (export_clause
        (export_specifier
            name: (identifier) @reexport.name))
    source: (string) @reexport.source) @reexport.statement

; CommonJS export
(expression_statement
    (assignment_expression
        left: (member_expression
            object: (identifier) @commonjs_export.module
            (#match? @commonjs_export.module "^module$")
            property: (property_identifier) @commonjs_export.exports
            (#match? @commonjs_export.exports "^exports$"))
        right: (_) @commonjs_export.value)) @commonjs_export.statement

; exports.name = value
(expression_statement
    (assignment_expression
        left: (member_expression
            object: (identifier) @exports_prop.object
            (#match? @exports_prop.object "^exports$")
            property: (property_identifier) @exports_prop.name)
        right: (_) @exports_prop.value)) @exports_prop.statement

; ====================
; OBJECT METHODS
; ====================

; Object method shorthand
(pair
    key: (property_identifier) @object_method.name
    value: (function) @object_method.function) @object_method.definition

; Object method shorthand (ES6)
(method_definition
    name: (property_identifier) @shorthand_method.name) @shorthand_method.definition

; ====================
; CLASS FIELDS
; ====================

; Public field
(field_definition
    property: (property_identifier) @public_field.name
    value: (_)? @public_field.value) @public_field.definition

; Private field (with # prefix)
(field_definition
    property: (private_property_identifier) @private_field.name
    value: (_)? @private_field.value) @private_field.definition

; Static field
(field_definition
    "static" @static_field.keyword
    property: (property_identifier) @static_field.name
    value: (_)? @static_field.value) @static_field.definition

; ====================
; JSX ELEMENTS
; ====================

; JSX element
(jsx_element
    open_tag: (jsx_opening_element
        name: (identifier) @jsx_element.name)) @jsx_element.definition

; JSX self-closing element
(jsx_self_closing_element
    name: (identifier) @jsx_self_closing.name) @jsx_self_closing.definition

; JSX component (capitalized - React component)
(jsx_element
    open_tag: (jsx_opening_element
        name: (identifier) @jsx_component.name
        (#match? @jsx_component.name "^[A-Z]"))) @jsx_component.definition

; JSX fragment
(jsx_fragment) @jsx_fragment.definition

; ====================
; IIFE (Immediately Invoked Function Expression)
; ====================

; IIFE pattern
(call_expression
    function: (parenthesized_expression
        (function) @iife.function)) @iife.call

; Arrow IIFE
(call_expression
    function: (parenthesized_expression
        (arrow_function) @arrow_iife.function)) @arrow_iife.call

; ====================
; CALLBACK PATTERNS
; ====================

; Callback function argument
(call_expression
    arguments: (arguments
        (arrow_function
            parameters: (formal_parameters) @callback_arrow.params
            body: (_) @callback_arrow.body))) @callback_arrow.call

(call_expression
    arguments: (arguments
        (function
            parameters: (formal_parameters) @callback_function.params
            body: (statement_block) @callback_function.body))) @callback_function.call

; ====================
; COMMENTS / DOCUMENTATION
; ====================

; Single-line comment
(comment) @comment.line

; JSDoc comment
(comment) @jsdoc.comment
    (#match? @jsdoc.comment "^/\\*\\*")

; Hash-bang (shebang)
(hash_bang_line) @shebang.line
