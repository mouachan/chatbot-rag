{{/*
Common labels
*/}}
{{- define "chatbot-rag.labels" -}}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
{{- end }}

{{/*
Selector labels for the application
*/}}
{{- define "chatbot-rag.selectorLabels" -}}
app: {{ .Values.application.name }}
{{- end }}

{{/*
Selector labels for the database
*/}}
{{- define "chatbot-rag.dbSelectorLabels" -}}
app: {{ .Values.database.name }}
{{- end }}
