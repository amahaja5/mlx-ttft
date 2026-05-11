"""Load markdown prompt templates from the configured templates directory."""

from pathlib import Path
from typing import Optional

from scenario_agent.utils.logger import get_logger
from env_config import TEMPLATES_DIR

logger = get_logger(__name__)


class TemplateLoader:
    """Loads markdown templates from the templates directory."""
    
    def __init__(self, templates_dir: Optional[Path] = None):
        """Initialize the template loader
        
        Args:
            templates_dir: Path to templates directory. If None, uses the following priority:
                          1. TEMPLATES_DIR environment variable (from .env or OS env)
                          2. Default: {PROJECT_ROOT}/templates
        """
        if templates_dir is None:
            # Priority 1: Use TEMPLATES_DIR from environment (configured in env_config.py)
            templates_dir = Path(TEMPLATES_DIR)
        
        self.templates_dir = Path(templates_dir)
        
        if not self.templates_dir.exists():
            logger.warning(f"Templates directory does not exist: {self.templates_dir}")
            logger.warning(f"Creating templates directory: {self.templates_dir}")
            self.templates_dir.mkdir(parents=True, exist_ok=True)
        
        logger.debug(f"TemplateLoader initialized with directory: {self.templates_dir}")
    
    def load(self, template_name: str) -> str:
        """Load a markdown template by name
        
        Args:
            template_name: Name of the template file (with or without .md extension)
            
        Returns:
            Template content as a string
            
        Raises:
            FileNotFoundError: If template file doesn't exist
            
        Example:
            loader = TemplateLoader()
            content = loader.load("job_interviewer_zero_shot_short")
        """
        # Add .md extension if not present
        if not template_name.endswith('.md'):
            template_name = f"{template_name}.md"
        
        template_path = self.templates_dir / template_name
        
        if not template_path.exists():
            logger.error(f"Template not found: {template_path}")
            raise FileNotFoundError(
                f"Template '{template_name}' not found in {self.templates_dir}. "
                f"Available templates: {self.list_templates()}"
            )
        
        logger.debug(f"Loading template: {template_path}")
        
        try:
            with open(template_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            logger.info(f"✅ Loaded template: {template_name} ({len(content)} chars)")
            return content
            
        except Exception as e:
            logger.error(f"Error reading template {template_name}: {e}")
            raise
    
    def list_templates(self) -> list[str]:
        """List all available markdown templates
        
        Returns:
            List of template filenames (without .md extension)
            
        Example:
            loader = TemplateLoader()
            templates = loader.list_templates()
            # ['job_interviewer_zero_shot_short', 'session_opening', ...]
        """
        if not self.templates_dir.exists():
            return []
        
        templates = []
        for file_path in self.templates_dir.glob("*.md"):
            template_name = file_path.stem  # filename without extension
            templates.append(template_name)
        
        logger.debug(f"Found {len(templates)} templates: {templates}")
        return sorted(templates)
    
    def exists(self, template_name: str) -> bool:
        """Check if a template exists
        
        Args:
            template_name: Name of the template (with or without .md extension)
            
        Returns:
            True if template exists, False otherwise
        """
        if not template_name.endswith('.md'):
            template_name = f"{template_name}.md"
        
        template_path = self.templates_dir / template_name
        return template_path.exists()
    
    def get_template_path(self, template_name: str) -> Path:
        """Get the full path to a template file
        
        Args:
            template_name: Name of the template (with or without .md extension)
            
        Returns:
            Path object for the template file
        """
        if not template_name.endswith('.md'):
            template_name = f"{template_name}.md"
        
        return self.templates_dir / template_name


# Convenience function for quick template loading
def load_template(template_name: str, templates_dir: Optional[Path] = None) -> str:
    """Convenience function to quickly load a template
    
    Args:
        template_name: Name of the template to load
        templates_dir: Optional custom templates directory
        
    Returns:
        Template content as string
        
    Example:
        content = load_template("job_interviewer_zero_shot_short")
    """
    loader = TemplateLoader(templates_dir)
    return loader.load(template_name)
