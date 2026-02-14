import config from '@app/config';
import {
  Button,
  Content,
  DrawerActions,
  DrawerCloseButton,
  DrawerHead,
  DrawerPanelBody,
  DrawerPanelContent,
  Flex,
  FlexItem,
  FormGroup,
  Slider,
  Switch,
  TextInput,
  Spinner,
} from '@patternfly/react-core';
import { TrashIcon, UploadIcon } from '@patternfly/react-icons';
import React from 'react';
import { RagConfig, RagDocument } from './classes';
import Emitter from '../../utils/emitter';

interface RagSettingsProps {
  ragConfig: RagConfig;
  onRagConfigChange: (config: RagConfig) => void;
  onClose: () => void;
}

const RagSettings: React.FC<RagSettingsProps> = ({ ragConfig, onRagConfigChange, onClose }) => {
  const [documents, setDocuments] = React.useState<RagDocument[]>([]);
  const [urlInput, setUrlInput] = React.useState<string>('');
  const [isIngesting, setIsIngesting] = React.useState<boolean>(false);
  const fileInputRef = React.useRef<HTMLInputElement>(null);

  // Load documents on mount
  React.useEffect(() => {
    fetchDocuments();
  }, []);

  const fetchDocuments = async () => {
    try {
      const response = await fetch(`${config.backend_api_url}/rag/documents`);
      if (response.ok) {
        const data = await response.json();
        setDocuments(data);
      }
    } catch (e) {
      console.error('Failed to fetch RAG documents:', e);
    }
  };

  const handleFileUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const files = event.target.files;
    if (!files || files.length === 0) return;

    setIsIngesting(true);
    const formData = new FormData();
    formData.append('file', files[0]);
    formData.append('chunk_size', String(ragConfig.chunk_size));
    formData.append('chunk_overlap', String(ragConfig.chunk_overlap));

    try {
      const response = await fetch(`${config.backend_api_url}/rag/ingest/file`, {
        method: 'POST',
        body: formData,
      });
      if (response.ok) {
        const result = await response.json();
        Emitter.emit('notification', {
          variant: 'success',
          title: 'Document ingested',
          description: `${result.filename}: ${result.chunk_count} chunks created`,
        });
        fetchDocuments();
      } else {
        const err = await response.json();
        Emitter.emit('notification', {
          variant: 'danger',
          title: 'Ingestion failed',
          description: err.detail || 'Unknown error',
        });
      }
    } catch (e) {
      Emitter.emit('notification', {
        variant: 'danger',
        title: 'Ingestion failed',
        description: String(e),
      });
    } finally {
      setIsIngesting(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleUrlIngest = async () => {
    if (!urlInput.trim()) return;

    setIsIngesting(true);
    const formData = new FormData();
    formData.append('url', urlInput.trim());
    formData.append('chunk_size', String(ragConfig.chunk_size));
    formData.append('chunk_overlap', String(ragConfig.chunk_overlap));

    try {
      const response = await fetch(`${config.backend_api_url}/rag/ingest/url`, {
        method: 'POST',
        body: formData,
      });
      if (response.ok) {
        const result = await response.json();
        Emitter.emit('notification', {
          variant: 'success',
          title: 'URL ingested',
          description: `${result.chunk_count} chunks created from URL`,
        });
        setUrlInput('');
        fetchDocuments();
      } else {
        const err = await response.json();
        Emitter.emit('notification', {
          variant: 'danger',
          title: 'URL ingestion failed',
          description: err.detail || 'Unknown error',
        });
      }
    } catch (e) {
      Emitter.emit('notification', {
        variant: 'danger',
        title: 'URL ingestion failed',
        description: String(e),
      });
    } finally {
      setIsIngesting(false);
    }
  };

  const handleDeleteDocument = async (docId: number) => {
    try {
      const response = await fetch(`${config.backend_api_url}/rag/documents/${docId}`, {
        method: 'DELETE',
      });
      if (response.ok) {
        fetchDocuments();
      }
    } catch (e) {
      console.error('Failed to delete document:', e);
    }
  };

  const updateConfig = (partial: Partial<RagConfig>) => {
    onRagConfigChange({ ...ragConfig, ...partial });
  };

  return (
    <DrawerPanelContent widths={{ default: 'width_33' }}>
      <DrawerHead>
        <Content component="h3">RAG Settings</Content>
        <DrawerActions>
          <DrawerCloseButton onClick={onClose} />
        </DrawerActions>
      </DrawerHead>
      <DrawerPanelBody>
        <Flex direction={{ default: 'column' }} spaceItems={{ default: 'spaceItemsMd' }}>
          {/* RAG Toggle */}
          <FlexItem>
            <Switch
              id="rag-toggle"
              label="RAG Enabled"
              isChecked={ragConfig.rag_enabled}
              onChange={(_e, checked) => updateConfig({ rag_enabled: checked })}
            />
          </FlexItem>

          {/* Temperature */}
          <FlexItem>
            <FormGroup label={`Temperature: ${ragConfig.temperature.toFixed(1)}`} fieldId="rag-temperature">
              <Slider
                id="rag-temperature"
                value={ragConfig.temperature * 10}
                min={0}
                max={20}
                onChange={(_e, value) => updateConfig({ temperature: value / 10 })}
                areCustomStepsContinuous
              />
            </FormGroup>
          </FlexItem>

          {/* Chunk Size */}
          <FlexItem>
            <FormGroup label={`Chunk Size: ${ragConfig.chunk_size}`} fieldId="rag-chunk-size">
              <Slider
                id="rag-chunk-size"
                value={ragConfig.chunk_size}
                min={200}
                max={4000}
                step={100}
                onChange={(_e, value) => updateConfig({ chunk_size: value })}
                areCustomStepsContinuous
              />
            </FormGroup>
          </FlexItem>

          {/* Chunk Overlap */}
          <FlexItem>
            <FormGroup label={`Chunk Overlap: ${ragConfig.chunk_overlap}`} fieldId="rag-chunk-overlap">
              <Slider
                id="rag-chunk-overlap"
                value={ragConfig.chunk_overlap}
                min={0}
                max={1000}
                step={50}
                onChange={(_e, value) => updateConfig({ chunk_overlap: value })}
                areCustomStepsContinuous
              />
            </FormGroup>
          </FlexItem>

          {/* Top-K */}
          <FlexItem>
            <FormGroup label={`Top-K: ${ragConfig.top_k}`} fieldId="rag-top-k">
              <Slider
                id="rag-top-k"
                value={ragConfig.top_k}
                min={1}
                max={20}
                onChange={(_e, value) => updateConfig({ top_k: value })}
                areCustomStepsContinuous
              />
            </FormGroup>
          </FlexItem>

          {/* File Upload */}
          <FlexItem>
            <Content component="h4">Upload Document</Content>
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.txt,.md,.docx"
              style={{ display: 'none' }}
              onChange={handleFileUpload}
            />
            <Button
              variant="secondary"
              icon={<UploadIcon />}
              onClick={() => fileInputRef.current?.click()}
              isDisabled={isIngesting}
              isLoading={isIngesting}
            >
              Upload File
            </Button>
          </FlexItem>

          {/* URL Ingestion */}
          <FlexItem>
            <Content component="h4">Ingest from URL</Content>
            <Flex>
              <FlexItem grow={{ default: 'grow' }}>
                <TextInput
                  id="rag-url-input"
                  value={urlInput}
                  onChange={(_e, value) => setUrlInput(value)}
                  placeholder="https://..."
                  isDisabled={isIngesting}
                />
              </FlexItem>
              <FlexItem>
                <Button
                  variant="primary"
                  onClick={handleUrlIngest}
                  isDisabled={isIngesting || !urlInput.trim()}
                  isLoading={isIngesting}
                >
                  Ingest
                </Button>
              </FlexItem>
            </Flex>
          </FlexItem>

          {/* Documents List */}
          <FlexItem>
            <Content component="h4">Ingested Documents ({documents.length})</Content>
            {documents.length === 0 && (
              <Content component="p" className="pf-v6-u-color-200">
                No documents ingested yet.
              </Content>
            )}
            {documents.map((doc) => (
              <Flex
                key={doc.id}
                alignItems={{ default: 'alignItemsCenter' }}
                spaceItems={{ default: 'spaceItemsSm' }}
                style={{ borderBottom: '1px solid var(--pf-t--global--border--color--default)', padding: '8px 0' }}
              >
                <FlexItem grow={{ default: 'grow' }}>
                  <Content component="p" style={{ margin: 0, fontWeight: 'bold', fontSize: '0.85em' }}>
                    {doc.filename}
                  </Content>
                  <Content component="p" style={{ margin: 0, fontSize: '0.75em', opacity: 0.7 }}>
                    {doc.chunk_count} chunks | {doc.source_type} | {doc.status}
                  </Content>
                </FlexItem>
                <FlexItem>
                  <Button
                    variant="plain"
                    aria-label="Delete document"
                    onClick={() => handleDeleteDocument(doc.id)}
                  >
                    <TrashIcon />
                  </Button>
                </FlexItem>
              </Flex>
            ))}
          </FlexItem>
        </Flex>
      </DrawerPanelBody>
    </DrawerPanelContent>
  );
};

export default RagSettings;
