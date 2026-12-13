output "lake_bucket" { value = aws_s3_bucket.lake.bucket }
output "api_url" { value = aws_apprunner_service.api.service_url }
output "ecr_api" { value = aws_ecr_repository.api.repository_url }
