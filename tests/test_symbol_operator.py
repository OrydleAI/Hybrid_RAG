"""
Tests for Symbol Operator functionality.

Tests the Serena Feature gap implementations:
- find_symbol (cross-file symbol search)
- insert_after_symbol (code insertion)
- replace_symbol (symbol replacement)
- find_referencing_symbols (deep reference analysis)
"""
import pytest
import os
import tempfile
import shutil
from pathlib import Path

from src.indexing.symbol_operator import (
    SymbolOperator,
    SymbolMatch,
    CodeEdit,
    ReferencingSymbol,
    SymbolSearchScope,
    create_symbol_operator
)
from src.indexing.tree_sitter_parser import TreeSitterParser
from src.models.symbols import SymbolType


# ============ Fixtures ============

@pytest.fixture
def temp_workspace():
    """Create a temporary workspace with sample Python files."""
    workspace = tempfile.mkdtemp(prefix="symbol_test_")
    
    # Create sample Python files
    main_py = Path(workspace) / "main.py"
    main_py.write_text('''"""Main module."""

def greet(name: str) -> str:
    """Greet a person by name."""
    return f"Hello, {name}!"


def process_data(data: list) -> dict:
    """Process input data."""
    result = {}
    for item in data:
        result[item] = len(item)
    return result


class UserManager:
    """Manage user operations."""
    
    def __init__(self):
        self.users = []
    
    def add_user(self, name: str):
        """Add a new user."""
        self.users.append(name)
        greet(name)
    
    def get_users(self) -> list:
        """Get all users."""
        return self.users
''')
    
    utils_py = Path(workspace) / "utils.py"
    utils_py.write_text('''"""Utility functions."""

from main import greet, UserManager


def format_greeting(name: str) -> str:
    """Format a greeting message."""
    return greet(name).upper()


def batch_process(names: list):
    """Process multiple names."""
    manager = UserManager()
    for name in names:
        manager.add_user(name)
    return manager.get_users()


class ExtendedManager(UserManager):
    """Extended user manager with extra features."""
    
    def remove_user(self, name: str):
        """Remove a user."""
        if name in self.users:
            self.users.remove(name)
''')
    
    # Create a subdirectory with more files
    subdir = Path(workspace) / "helpers"
    subdir.mkdir()
    
    helpers_py = subdir / "helpers.py"
    helpers_py.write_text('''"""Helper functions."""

def helper_greet():
    """Helper greeting function."""
    return "Hi!"


def calculate(x: int, y: int) -> int:
    """Calculate sum."""
    return x + y
''')
    
    yield workspace
    
    # Cleanup
    shutil.rmtree(workspace, ignore_errors=True)


@pytest.fixture
def parser():
    """Create a TreeSitterParser instance."""
    return TreeSitterParser()


@pytest.fixture
def operator(temp_workspace, parser):
    """Create a SymbolOperator for the temp workspace."""
    return SymbolOperator(
        parser=parser,
        workspace_path=temp_workspace
    )


# ============ Initialization Tests ============

@pytest.mark.asyncio
async def test_operator_initialization(temp_workspace, parser):
    """Test that the operator initializes and builds index."""
    operator = SymbolOperator(parser=parser)
    await operator.initialize(temp_workspace)
    
    # Should have indexed files
    assert operator.get_indexed_files_count() > 0
    assert operator.get_symbol_count() > 0


@pytest.mark.asyncio
async def test_factory_function(temp_workspace):
    """Test the create_symbol_operator factory."""
    operator = await create_symbol_operator(temp_workspace, use_lsp=False)
    
    assert operator is not None
    assert operator.workspace_path == os.path.abspath(temp_workspace)
    assert operator.get_indexed_files_count() > 0


# ============ find_symbol Tests ============

@pytest.mark.asyncio
async def test_find_symbol_exact_match(operator, temp_workspace):
    """Test finding symbol by exact name."""
    await operator.initialize(temp_workspace)
    
    matches = await operator.find_symbol("greet")
    
    assert len(matches) >= 1
    assert any(m.symbol.name == "greet" for m in matches)


@pytest.mark.asyncio
async def test_find_symbol_with_type_filter(operator, temp_workspace):
    """Test finding symbol filtered by type."""
    await operator.initialize(temp_workspace)
    
    # Find only classes
    matches = await operator.find_symbol("UserManager", symbol_type=SymbolType.CLASS)
    
    assert len(matches) >= 1
    assert all(m.symbol.type == SymbolType.CLASS for m in matches)


@pytest.mark.asyncio
async def test_find_symbol_fuzzy_match(operator, temp_workspace):
    """Test fuzzy symbol search."""
    await operator.initialize(temp_workspace)
    
    # Fuzzy search for "gre" should find "greet"
    matches = await operator.find_symbol("gre", fuzzy=True)
    
    assert len(matches) >= 1
    assert any(m.symbol.name == "greet" for m in matches)


@pytest.mark.asyncio
async def test_find_symbol_in_specific_file(operator, temp_workspace):
    """Test finding symbol in a specific file."""
    await operator.initialize(temp_workspace)
    
    main_file = os.path.join(temp_workspace, "main.py")
    matches = await operator.find_symbol("greet", file_path=main_file)
    
    assert len(matches) == 1
    assert matches[0].file_path == main_file


@pytest.mark.asyncio
async def test_find_symbol_returns_context(operator, temp_workspace):
    """Test that find_symbol returns context lines."""
    await operator.initialize(temp_workspace)
    
    matches = await operator.find_symbol("process_data")
    
    assert len(matches) >= 1
    match = matches[0]
    # Context should be populated
    assert isinstance(match.context_before, list)
    assert isinstance(match.context_after, list)


@pytest.mark.asyncio
async def test_find_symbol_no_results(operator, temp_workspace):
    """Test that non-existent symbol returns empty list."""
    await operator.initialize(temp_workspace)
    
    matches = await operator.find_symbol("nonexistent_symbol_xyz")
    
    assert len(matches) == 0


# ============ insert_after_symbol Tests ============

@pytest.mark.asyncio
async def test_insert_after_symbol_generates_edit(operator, temp_workspace):
    """Test that insert_after_symbol generates proper CodeEdit."""
    await operator.initialize(temp_workspace)
    
    # Find the greet function
    matches = await operator.find_symbol("greet")
    assert len(matches) >= 1
    
    symbol_id = matches[0].symbol.id
    
    # Generate edit (don't apply)
    edit = await operator.insert_after_symbol(
        symbol_id=symbol_id,
        code='def farewell(name: str) -> str:\n    return f"Goodbye, {name}!"'
    )
    
    assert edit is not None
    assert isinstance(edit, CodeEdit)
    assert 'farewell' in edit.new_text
    assert edit.file_path.endswith('.py')


@pytest.mark.asyncio
async def test_insert_after_symbol_preserves_indentation(operator, temp_workspace):
    """Test that insertion preserves indentation."""
    await operator.initialize(temp_workspace)
    
    # Find a method inside class
    matches = await operator.find_symbol("add_user")
    assert len(matches) >= 1
    
    symbol_id = matches[0].symbol.id
    
    edit = await operator.insert_after_symbol(
        symbol_id=symbol_id,
        code='def new_method(self):\n    pass',
        preserve_indentation=True
    )
    
    assert edit is not None
    # Should have proper indentation
    assert '    ' in edit.new_text  # Should have indentation


@pytest.mark.asyncio
async def test_insert_after_symbol_not_found(operator, temp_workspace):
    """Test that insert fails gracefully for non-existent symbol."""
    await operator.initialize(temp_workspace)
    
    edit = await operator.insert_after_symbol(
        symbol_id="nonexistent:1:fake",
        code='def test(): pass'
    )
    
    assert edit is None


@pytest.mark.asyncio
async def test_insert_after_symbol_apply(operator, temp_workspace):
    """Test applying an insertion edit."""
    await operator.initialize(temp_workspace)
    
    # Find the greet function
    matches = await operator.find_symbol("greet")
    symbol_id = matches[0].symbol.id
    
    edit = await operator.insert_after_symbol(
        symbol_id=symbol_id,
        code='def test_inserted() -> str:\n    return "inserted"'
    )
    
    # Apply the edit
    success = await operator.apply_edit(edit)
    assert success
    
    # Verify the file was modified
    with open(edit.file_path, 'r') as f:
        content = f.read()
    
    assert 'test_inserted' in content


# ============ replace_symbol Tests ============

@pytest.mark.asyncio
async def test_replace_symbol_generates_edit(operator, temp_workspace):
    """Test that replace_symbol generates proper CodeEdit."""
    await operator.initialize(temp_workspace)
    
    # Find the helper_greet function
    matches = await operator.find_symbol("helper_greet")
    assert len(matches) >= 1
    
    symbol_id = matches[0].symbol.id
    
    new_code = '''def helper_greet():
    """Updated helper greeting."""
    return "Hello there!"'''
    
    edit = await operator.replace_symbol(
        symbol_id=symbol_id,
        new_code=new_code
    )
    
    assert edit is not None
    assert isinstance(edit, CodeEdit)
    assert 'Hello there!' in edit.new_text


@pytest.mark.asyncio
async def test_replace_symbol_not_found(operator, temp_workspace):
    """Test that replace fails gracefully for non-existent symbol."""
    await operator.initialize(temp_workspace)
    
    edit = await operator.replace_symbol(
        symbol_id="nonexistent:1:fake",
        new_code='def test(): pass'
    )
    
    assert edit is None


@pytest.mark.asyncio
async def test_replace_symbol_apply(operator, temp_workspace):
    """Test applying a replacement edit."""
    await operator.initialize(temp_workspace)
    
    # Find the calculate function
    matches = await operator.find_symbol("calculate")
    assert len(matches) >= 1
    symbol_id = matches[0].symbol.id
    
    new_code = '''def calculate(x: int, y: int) -> int:
    """Calculate product."""
    return x * y'''
    
    edit = await operator.replace_symbol(
        symbol_id=symbol_id,
        new_code=new_code
    )
    
    success = await operator.apply_replacement(edit)
    assert success
    
    # Verify the file was modified
    with open(edit.file_path, 'r') as f:
        content = f.read()
    
    assert 'x * y' in content
    assert 'product' in content


# ============ find_referencing_symbols Tests ============

@pytest.mark.asyncio
async def test_find_references_import(operator, temp_workspace):
    """Test finding import references."""
    await operator.initialize(temp_workspace)
    
    # Find greet function which is imported in utils.py
    matches = await operator.find_symbol("greet")
    main_greet = next(m for m in matches if 'main.py' in m.file_path)
    
    references = await operator.find_referencing_symbols(
        symbol_id=main_greet.symbol.id,
        include_imports=True,
        include_calls=True,
        include_inheritance=False
    )
    
    # Should find import and call references
    assert len(references) >= 1
    
    # Check for import reference
    import_refs = [r for r in references if r.reference_type == "import"]
    assert len(import_refs) >= 1


@pytest.mark.asyncio
async def test_find_references_call(operator, temp_workspace):
    """Test finding function call references."""
    await operator.initialize(temp_workspace)
    
    # Find greet function
    matches = await operator.find_symbol("greet")
    main_greet = next(m for m in matches if 'main.py' in m.file_path)
    
    references = await operator.find_referencing_symbols(
        symbol_id=main_greet.symbol.id,
        include_imports=False,
        include_calls=True,
        include_inheritance=False
    )
    
    # Should find call references
    call_refs = [r for r in references if r.reference_type == "call"]
    assert len(call_refs) >= 1


@pytest.mark.asyncio
async def test_find_references_inheritance(operator, temp_workspace):
    """Test finding inheritance references."""
    await operator.initialize(temp_workspace)
    
    # Find UserManager class which is inherited
    matches = await operator.find_symbol("UserManager", symbol_type=SymbolType.CLASS)
    assert len(matches) >= 1
    
    references = await operator.find_referencing_symbols(
        symbol_id=matches[0].symbol.id,
        include_imports=False,
        include_calls=False,
        include_inheritance=True
    )
    
    # Should find inheritance reference (ExtendedManager extends UserManager)
    inherit_refs = [r for r in references if r.reference_type == "inheritance"]
    assert len(inherit_refs) >= 1


@pytest.mark.asyncio
async def test_find_references_filters(operator, temp_workspace):
    """Test that reference filters work correctly."""
    await operator.initialize(temp_workspace)
    
    matches = await operator.find_symbol("greet")
    main_greet = next(m for m in matches if 'main.py' in m.file_path)
    
    # Only imports
    import_only = await operator.find_referencing_symbols(
        symbol_id=main_greet.symbol.id,
        include_imports=True,
        include_calls=False,
        include_inheritance=False
    )
    
    # All references
    all_refs = await operator.find_referencing_symbols(
        symbol_id=main_greet.symbol.id,
        include_imports=True,
        include_calls=True,
        include_inheritance=True
    )
    
    # All refs should be >= import only
    assert len(all_refs) >= len(import_only)


# ============ Cache Tests ============

@pytest.mark.asyncio
async def test_clear_cache(operator, temp_workspace):
    """Test that cache clearing works."""
    await operator.initialize(temp_workspace)
    
    initial_count = operator.get_indexed_files_count()
    assert initial_count > 0
    
    operator.clear_cache()
    
    assert operator.get_indexed_files_count() == 0
    assert operator.get_symbol_count() == 0


@pytest.mark.asyncio
async def test_reindex_after_cache_clear(operator, temp_workspace):
    """Test that reindexing after cache clear works."""
    await operator.initialize(temp_workspace)
    
    operator.clear_cache()
    
    # Search should trigger reindexing
    matches = await operator.find_symbol("greet")
    assert len(matches) >= 1


# ============ Edge Cases ============

@pytest.mark.asyncio
async def test_empty_workspace(parser):
    """Test handling of empty workspace."""
    with tempfile.TemporaryDirectory() as empty_ws:
        operator = SymbolOperator(parser=parser)
        await operator.initialize(empty_ws)
        
        matches = await operator.find_symbol("anything")
        assert len(matches) == 0


@pytest.mark.asyncio
async def test_malformed_symbol_id(operator, temp_workspace):
    """Test handling of malformed symbol IDs."""
    await operator.initialize(temp_workspace)
    
    # Various malformed IDs
    edit = await operator.insert_after_symbol("malformed", "code")
    assert edit is None
    
    edit = await operator.replace_symbol("also:malformed", "code")
    assert edit is None


@pytest.mark.asyncio
async def test_fuzzy_match_scoring(operator, temp_workspace):
    """Test that fuzzy match scoring works correctly."""
    await operator.initialize(temp_workspace)
    
    # Exact match should score highest
    matches = await operator.find_symbol("greet", fuzzy=True)
    exact_match = next((m for m in matches if m.symbol.name == "greet"), None)
    assert exact_match is not None
    assert exact_match.match_score == 1.0


@pytest.mark.asyncio
async def test_symbol_type_enum_conversion(operator, temp_workspace):
    """Test that symbol type filtering handles enum correctly."""
    await operator.initialize(temp_workspace)
    
    # Test with enum
    matches = await operator.find_symbol(
        "UserManager",
        symbol_type=SymbolType.CLASS
    )
    assert all(m.symbol.type == SymbolType.CLASS for m in matches)


# ============ Integration Tests ============

@pytest.mark.asyncio
async def test_full_workflow(operator, temp_workspace):
    """Test a complete workflow: find, replace, verify."""
    await operator.initialize(temp_workspace)
    
    # 1. Find a symbol
    matches = await operator.find_symbol("helper_greet")
    assert len(matches) >= 1
    symbol_id = matches[0].symbol.id
    
    # 2. Find its references
    refs = await operator.find_referencing_symbols(symbol_id)
    # Store reference count
    
    # 3. Replace the symbol
    new_code = '''def helper_greet():
    """Updated function."""
    return "Updated greeting!"'''
    
    edit = await operator.replace_symbol(symbol_id, new_code)
    assert edit is not None
    
    success = await operator.apply_replacement(edit)
    assert success
    
    # 4. Verify the change
    with open(edit.file_path, 'r') as f:
        content = f.read()
    assert 'Updated greeting!' in content


@pytest.mark.asyncio
async def test_insert_and_find(operator, temp_workspace):
    """Test inserting code and then finding the new symbol."""
    await operator.initialize(temp_workspace)
    
    # Find existing symbol
    matches = await operator.find_symbol("greet")
    symbol_id = matches[0].symbol.id
    
    # Insert new function
    new_function = '''def newly_inserted_function():
    """A newly inserted function."""
    return "I am new!"'''
    
    edit = await operator.insert_after_symbol(symbol_id, new_function)
    await operator.apply_edit(edit)
    
    # Clear cache to force reindex
    operator.clear_cache()
    
    # Should now find the new function
    new_matches = await operator.find_symbol("newly_inserted_function")
    assert len(new_matches) >= 1
