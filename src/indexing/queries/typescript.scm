; ============================================================================
; TypeScript Tree-sitter Queries for Symbol Extraction
; ============================================================================
; This file contains Tree-sitter query patterns for extracting symbols,
; imports, exports, and other code elements from TypeScript source files.
; ============================================================================

; ====================
; FUNCTION DECLARATIONS
; ====================

; Regular function declaration
(function_declaration
    name: (identifier) @function.name
    parameters: (formal_parameters) @function.params
    return_type: (type_annotation)? @function.return_type
    body: (statement_block) @function.body) @function.declaration

; Async function declaration
(function_declaration
    "async" @function.async_keyword
    name: (identifier) @async_function.name
    parameters: (formal_parameters) @async_function.params
    body: (statement_block) @async_function.body) @async_function.declaration

; Generator function
(generator_function_declaration
    name: (identifier) @generator.name
    parameters: (formal_parameters) @generator.params
    body: (statement_block) @generator.body) @generator.declaration

; ====================
; ARROW FUNCTIONS
; ====================

; Arrow function assigned to const/let
(lexical_declaration
    (variable_declarator
        name: (identifier) @arrow_function.name
        value: (arrow_function
            parameters: (formal_parameters)? @arrow_function.params
            body: (_) @arrow_function.body))) @arrow_function.declaration

; Async arrow function
(lexical_declaration
    (variable_declarator
        name: (identifier) @async_arrow.name
        value: (arrow_function
            "async" @async_arrow.async_keyword
            body: (_) @async_arrow.body))) @async_arrow.declaration

; ====================
; CLASS DECLARATIONS
; ====================

; Simple class declaration
(class_declaration
    name: (type_identifier) @class.name
    body: (class_body) @class.body) @class.declaration

; Class with extends
(class_declaration
    name: (type_identifier) @class.name
    (class_heritage
        (extends_clause
            value: (identifier) @class.extends))
    body: (class_body) @class.body) @class.declaration.with_extends

; Class with implements
(class_declaration
    name: (type_identifier) @class.name
    (class_heritage
        (implements_clause
            (type_identifier) @class.implements))
    body: (class_body) @class.body) @class.declaration.with_implements

; Abstract class
(abstract_class_declaration
    name: (type_identifier) @abstract_class.name
    body: (class_body) @abstract_class.body) @abstract_class.declaration

; ====================
; METHOD DEFINITIONS
; ====================

; Instance method
(method_definition
    name: (property_identifier) @method.name
    parameters: (formal_parameters) @method.params
    return_type: (type_annotation)? @method.return_type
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

; Abstract method
(abstract_method_definition
    name: (property_identifier) @abstract_method.name
    parameters: (formal_parameters) @abstract_method.params
    return_type: (type_annotation)? @abstract_method.return_type) @abstract_method.definition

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
; INTERFACE DECLARATIONS
; ====================

; Interface declaration
(interface_declaration
    name: (type_identifier) @interface.name
    body: (interface_body) @interface.body) @interface.declaration

; Interface extending other interfaces
(interface_declaration
    name: (type_identifier) @interface.name
    (extends_type_clause
        (type_identifier) @interface.extends)
    body: (interface_body) @interface.body) @interface.declaration.with_extends

; Interface method signature
(interface_declaration
    body: (interface_body
        (method_signature
            name: (property_identifier) @interface_method.name
            parameters: (formal_parameters) @interface_method.params
            return_type: (type_annotation)? @interface_method.return_type))) @interface_method.signature

; Interface property signature
(interface_declaration
    body: (interface_body
        (property_signature
            name: (property_identifier) @interface_property.name
            type: (type_annotation)? @interface_property.type))) @interface_property.signature

; ====================
; TYPE ALIAS DECLARATIONS
; ====================

; Simple type alias
(type_alias_declaration
    name: (type_identifier) @type_alias.name
    value: (_) @type_alias.value) @type_alias.declaration

; Generic type alias
(type_alias_declaration
    name: (type_identifier) @generic_type.name
    type_parameters: (type_parameters) @generic_type.params
    value: (_) @generic_type.value) @generic_type.declaration

; ====================
; ENUM DECLARATIONS
; ====================

; Enum declaration
(enum_declaration
    name: (identifier) @enum.name
    body: (enum_body) @enum.body) @enum.declaration

; Const enum declaration
(enum_declaration
    "const" @const_enum.const_keyword
    name: (identifier) @const_enum.name
    body: (enum_body) @const_enum.body) @const_enum.declaration

; Enum member
(enum_declaration
    body: (enum_body
        (enum_assignment
            name: (property_identifier) @enum_member.name
            value: (_)? @enum_member.value))) @enum_member.definition

; ====================
; VARIABLE DECLARATIONS
; ====================

; const declaration
(lexical_declaration
    "const" @const.keyword
    (variable_declarator
        name: (identifier) @const.name
        type: (type_annotation)? @const.type
        value: (_)? @const.value)) @const.declaration

; let declaration
(lexical_declaration
    "let" @let.keyword
    (variable_declarator
        name: (identifier) @let.name
        type: (type_annotation)? @let.type
        value: (_)? @let.value)) @let.declaration

; var declaration
(variable_declaration
    (variable_declarator
        name: (identifier) @var.name
        type: (type_annotation)? @var.type
        value: (_)? @var.value)) @var.declaration

; Destructuring assignment
(lexical_declaration
    (variable_declarator
        name: (object_pattern
            (shorthand_property_identifier_pattern) @destructure.property))) @destructure.declaration

(lexical_declaration
    (variable_declarator
        name: (array_pattern
            (identifier) @array_destructure.element))) @array_destructure.declaration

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

; Type-only import
(import_statement
    "type" @type_import.keyword
    (import_clause
        (named_imports
            (import_specifier
                name: (identifier) @type_import.name)))
    source: (string) @type_import.source) @type_import.statement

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

; Export declaration
(export_statement
    declaration: (function_declaration
        name: (identifier) @exported_function.name)) @exported_function.statement

(export_statement
    declaration: (class_declaration
        name: (type_identifier) @exported_class.name)) @exported_class.statement

(export_statement
    declaration: (interface_declaration
        name: (type_identifier) @exported_interface.name)) @exported_interface.statement

(export_statement
    declaration: (type_alias_declaration
        name: (type_identifier) @exported_type.name)) @exported_type.statement

(export_statement
    declaration: (enum_declaration
        name: (identifier) @exported_enum.name)) @exported_enum.statement

; Re-export
(export_statement
    source: (string) @reexport.source) @reexport.statement

; ====================
; NAMESPACE / MODULE
; ====================

; Namespace declaration
(module
    name: (identifier) @namespace.name
    body: (statement_block) @namespace.body) @namespace.declaration

; ====================
; DECORATORS
; ====================

; Class decorator
(class_declaration
    decorator: (decorator
        (call_expression
            function: (identifier) @class_decorator.name))) @class_decorator.class

; Method decorator
(method_definition
    decorator: (decorator
        (call_expression
            function: (identifier) @method_decorator.name))) @method_decorator.method

; Property decorator
(public_field_definition
    decorator: (decorator
        (call_expression
            function: (identifier) @property_decorator.name))) @property_decorator.property

; ====================
; CLASS FIELDS
; ====================

; Public field
(public_field_definition
    name: (property_identifier) @public_field.name
    type: (type_annotation)? @public_field.type
    value: (_)? @public_field.value) @public_field.definition

; Private field (with # prefix)
(public_field_definition
    name: (private_property_identifier) @private_field.name
    type: (type_annotation)? @private_field.type
    value: (_)? @private_field.value) @private_field.definition

; ====================
; TYPE GUARDS
; ====================

; Type predicate function
(function_declaration
    name: (identifier) @type_guard.name
    return_type: (type_annotation
        (type_predicate))) @type_guard.declaration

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

; JSX component (capitalized)
(jsx_element
    open_tag: (jsx_opening_element
        name: (identifier) @jsx_component.name
        (#match? @jsx_component.name "^[A-Z]"))) @jsx_component.definition

; ====================
; COMMENTS / DOCUMENTATION
; ====================

; Single-line comment
(comment) @comment.line

; JSDoc comment
(comment) @jsdoc.comment
    (#match? @jsdoc.comment "^/\\*\\*")
