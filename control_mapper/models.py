from django.db import models
from django.core.validators import FileExtensionValidator


class ControlFile(models.Model):
    """Stores uploaded control inventory files"""
    name = models.CharField(max_length=255)
    file = models.FileField(
        upload_to='control_files/',
        validators=[FileExtensionValidator(allowed_extensions=['xlsx', 'xls', 'csv'])]
    )
    uploaded_at = models.DateTimeField(auto_now_add=True)
    sheet_name = models.CharField(max_length=100, default='', blank=True, help_text="Sheet name to read from (auto-detected if blank)")
    
    class Meta:
        ordering = ['-uploaded_at']
        verbose_name = "Control File"
        verbose_name_plural = "Control Files"
    
    def __str__(self):
        return self.name
    
    @property
    def control_count(self):
        """Return the number of controls in this file"""
        return self.controls.count()


class ControlRecord(models.Model):
    """Stores individual control records from Tab 2 (Control Inventory)"""
    control_file = models.ForeignKey(ControlFile, on_delete=models.CASCADE, related_name='controls')
    
    # Tab 2 columns
    product = models.CharField(max_length=255, blank=True, db_index=True)
    operational_process = models.CharField(max_length=255, blank=True)
    risk_id = models.CharField(max_length=100, blank=True, db_index=True)
    risk_category = models.CharField(max_length=255, blank=True, db_index=True)
    risk_statement = models.TextField(blank=True)
    inherent_risk = models.CharField(max_length=50, blank=True)
    residual_risk = models.CharField(max_length=50, blank=True)
    regulations = models.TextField(blank=True, help_text="Federal & State Regulations")
    control_id = models.CharField(max_length=100, blank=True, db_index=True, help_text="Control ID (auto-generated if missing)")
    control_name = models.CharField(max_length=500, blank=True)
    control_description = models.TextField(blank=True, db_index=True)
    control_owner = models.CharField(max_length=255, blank=True)
    key_control = models.CharField(max_length=10, blank=True)
    control_state = models.CharField(max_length=100, blank=True)
    control_type = models.CharField(max_length=100, blank=True)
    frequency = models.CharField(max_length=100, blank=True)
    level_of_automation = models.CharField(max_length=100, blank=True)
    merged_control = models.CharField(max_length=10, blank=True)
    partner_risk = models.CharField(max_length=10, blank=True)
    sox_flag = models.CharField(max_length=10, blank=True)
    
    # Metadata
    row_number = models.IntegerField(help_text="Original row number in the file")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        ordering = ['control_id', 'row_number']
        # Removed unique_together since control_id might be auto-generated
        indexes = [
            models.Index(fields=['control_file', 'control_id']),
            models.Index(fields=['control_file', 'risk_category']),
        ]
        verbose_name = "Control Record"
        verbose_name_plural = "Control Records"
    
    def __str__(self):
        return f"{self.control_id} - {self.control_name[:50]}"


class ControlMatch(models.Model):
    """Stores control matching results"""
    control_file = models.ForeignKey(ControlFile, on_delete=models.CASCADE, related_name='matches')
    matched_control = models.ForeignKey(ControlRecord, on_delete=models.SET_NULL, null=True, blank=True, related_name='matches')
    input_description = models.TextField()
    control_id_string = models.CharField(max_length=50, blank=True, help_text="Control ID from the record (e.g., '824387')")
    matched_control_name = models.CharField(max_length=255, blank=True)
    matched_description = models.TextField()
    similarity_score = models.FloatField()
    match_details = models.JSONField(default=dict, help_text="Additional match information")
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['-created_at']
        verbose_name = "Control Match"
        verbose_name_plural = "Control Matches"
    
    def __str__(self):
        return f"Match: {self.similarity_score:.2%}"
