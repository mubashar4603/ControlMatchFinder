from django.contrib import admin
from .models import ControlFile, ControlMatch, ControlRecord


@admin.register(ControlFile)
class ControlFileAdmin(admin.ModelAdmin):
    list_display = ['name', 'sheet_name', 'control_count', 'uploaded_at']
    list_filter = ['uploaded_at']
    search_fields = ['name']
    readonly_fields = ['control_count']


@admin.register(ControlRecord)
class ControlRecordAdmin(admin.ModelAdmin):
    list_display = ['control_id', 'control_name', 'product', 'risk_category', 'control_owner', 'control_file']
    list_filter = ['product', 'risk_category', 'control_type', 'control_state', 'key_control', 'sox_flag', 'control_file']
    search_fields = ['control_id', 'control_name', 'control_description', 'risk_id', 'control_owner']
    readonly_fields = ['created_at', 'updated_at']
    list_per_page = 50
    
    fieldsets = (
        ('Control Information', {
            'fields': ('control_file', 'control_id', 'control_name', 'control_description', 'control_owner')
        }),
        ('Risk Information', {
            'fields': ('product', 'operational_process', 'risk_id', 'risk_category', 'risk_statement', 
                      'inherent_risk', 'residual_risk', 'regulations')
        }),
        ('Control Details', {
            'fields': ('key_control', 'control_state', 'control_type', 'frequency', 'level_of_automation')
        }),
        ('Additional Information', {
            'fields': ('merged_control', 'partner_risk', 'sox_flag', 'row_number')
        }),
        ('Metadata', {
            'fields': ('created_at', 'updated_at')
        }),
    )


@admin.register(ControlMatch)
class ControlMatchAdmin(admin.ModelAdmin):
    list_display = ['control_id_string', 'matched_control_name', 'similarity_score', 'control_file', 'created_at']
    list_filter = ['created_at', 'control_file']
    search_fields = ['input_description', 'control_id_string', 'matched_control_name']
    readonly_fields = ['created_at']
    list_per_page = 50
