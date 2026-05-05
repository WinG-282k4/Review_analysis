from django.db import models
import json

class AnalysisResult(models.Model):
    original_filename = models.CharField(max_length=255)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    total_reviews = models.IntegerField(default=0)
    result_file = models.CharField(max_length=500, blank=True)
    
    # Statistics stored as JSON
    quality_stats = models.TextField(default='{}')
    package_stats = models.TextField(default='{}')
    shipping_stats = models.TextField(default='{}')

    class Meta:
        ordering = ['-uploaded_at']
        verbose_name = 'Kết quả phân tích'
        verbose_name_plural = 'Kết quả phân tích'

    def __str__(self):
        return f"{self.original_filename} - {self.uploaded_at.strftime('%d/%m/%Y %H:%M')}"

    def get_quality_stats(self):
        return json.loads(self.quality_stats)

    def get_package_stats(self):
        return json.loads(self.package_stats)

    def get_shipping_stats(self):
        return json.loads(self.shipping_stats)
