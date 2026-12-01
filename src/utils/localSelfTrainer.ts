// 100% Local Offline Self-Training Engine for Plant Health Guard: Deep Learning Based Disease Detection and Soil Analytics System
// Zero external AI, zero API keys — extracts 83-dim botanical features + 8-orientation dHashes
// and retrains the deterministic L2-regularized linear classifier locally in TypeScript.

import {
  trainLinearLeafModel,
  type LeafTrainingSample,
  type LeafVisualFeatures,
  type TrainedLinearModel,
} from './leafFeatureExtractor';
import {
  LEAF_TRAINING_DATASET,
  LEAF_TRAINED_LINEAR_MODEL,
} from '../data/leafTrainingDataset';

export interface CustomLeafSample extends LeafTrainingSample {
  trainedAt: string;
  source: 'confirm' | 'correction' | 'batch_upload' | 'imported';
}

export interface LocalModelBundle {
  dataset: LeafTrainingSample[];
  customSamples: CustomLeafSample[];
  linearModel: TrainedLinearModel;
  baseCount: number;
  customCount: number;
  totalCount: number;
  classCount: number;
  lastTrainedAt: string | null;
}

const STORAGE_KEY = 'kisan_rog_custom_leaf_training_v1';

let cachedSignature = '';
let cachedBundle: LocalModelBundle | null = null;

function computeSignature(samples: CustomLeafSample[]): string {
  return samples.map((s) => `${s.id}:${s.plantVillageClass}`).join('|');
}

export function loadCustomTrainingSamples(): CustomLeafSample[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is CustomLeafSample =>
        Boolean(
          item &&
            typeof item.id === 'string' &&
            typeof item.plantVillageClass === 'string' &&
            typeof item.crop === 'string' &&
            typeof item.diseaseName === 'string' &&
            item.features &&
            Array.isArray(item.features.hueHist) &&
            item.features.pathology
        )
    );
  } catch {
    return [];
  }
}

export function saveCustomTrainingSamples(samples: CustomLeafSample[]): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(samples));
    cachedSignature = '';
    cachedBundle = null;
  } catch {
    // If localStorage is near quota, trim thumbnails on older entries while keeping full mathematical features
    try {
      const compact = samples.map((s, idx) =>
        idx < samples.length - 12 ? { ...s, imageUrl: '' } : s
      );
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(compact));
      cachedSignature = '';
      cachedBundle = null;
    } catch {
      // Ignore storage quota failure gracefully
    }
  }
}

export function createCompactThumbnail(dataUrl: string, maxSide = 128): Promise<string> {
  return new Promise((resolve) => {
    if (typeof document === 'undefined' || !dataUrl) {
      resolve('');
      return;
    }
    const img = new Image();
    img.src = dataUrl;
    img.onload = () => {
      try {
        let w = img.naturalWidth || img.width || maxSide;
        let h = img.naturalHeight || img.height || maxSide;
        if (w > maxSide || h > maxSide) {
          const scale = maxSide / Math.max(w, h);
          w = Math.max(24, Math.round(w * scale));
          h = Math.max(24, Math.round(h * scale));
        }
        const canvas = document.createElement('canvas');
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d');
        if (!ctx) return resolve('');
        ctx.drawImage(img, 0, 0, w, h);
        resolve(canvas.toDataURL('image/jpeg', 0.68));
      } catch {
        resolve('');
      }
    };
    img.onerror = () => resolve('');
  });
}

export function buildCustomClassKey(crop: string, diseaseName: string, isHealthy: boolean): string {
  const cleanCrop = crop.trim().replace(/\s+/g, '_') || 'Custom_Crop';
  if (isHealthy) return `${cleanCrop}___healthy`;
  const cleanDisease = diseaseName.trim().replace(/\s+/g, '_') || 'Leaf_Spot';
  return `${cleanCrop}___${cleanDisease}`;
}

export function addCustomTrainingSamples(
  newEntries: Array<{
    fileName: string;
    thumbnailUrl: string;
    plantVillageClass: string;
    crop: string;
    diseaseName: string;
    isHealthy: boolean;
    features: LeafVisualFeatures;
    source: CustomLeafSample['source'];
  }>
): LocalModelBundle {
  const existing = loadCustomTrainingSamples();
  const now = new Date().toISOString();

  // Deduplicate by primary dHash so re-training the exact same photo updates its label cleanly instead of duplicating
  const byHash = new Map<string, CustomLeafSample>();
  for (const item of existing) {
    byHash.set(item.features.dHash, item);
  }

  for (let i = 0; i < newEntries.length; i++) {
    const entry = newEntries[i];
    const id = `custom_${Date.now()}_${i}_${entry.features.dHash.slice(0, 8)}`;
    const sample: CustomLeafSample = {
      id,
      fileName: entry.fileName || `trained_leaf_${i + 1}.jpg`,
      imageUrl: entry.thumbnailUrl || '',
      plantVillageClass: entry.plantVillageClass,
      crop: entry.crop.trim() || 'Crop',
      diseaseName: entry.isHealthy ? 'Healthy Crop' : entry.diseaseName.trim() || 'Leaf Spot',
      isHealthy: entry.isHealthy,
      features: entry.features,
      trainedAt: now,
      source: entry.source,
    };
    byHash.set(entry.features.dHash, sample);
  }

  const merged = Array.from(byHash.values());
  saveCustomTrainingSamples(merged);
  return getLocalTrainedModelBundle(true);
}

export function removeCustomTrainingSample(id: string): LocalModelBundle {
  const existing = loadCustomTrainingSamples();
  const filtered = existing.filter((s) => s.id !== id);
  saveCustomTrainingSamples(filtered);
  return getLocalTrainedModelBundle(true);
}

export function clearAllCustomTrainingSamples(): LocalModelBundle {
  saveCustomTrainingSamples([]);
  return getLocalTrainedModelBundle(true);
}

export function getLocalTrainedModelBundle(forceRetrain = false): LocalModelBundle {
  const customSamples = loadCustomTrainingSamples();
  const sig = computeSignature(customSamples);

  if (!forceRetrain && cachedBundle && cachedSignature === sig) {
    return cachedBundle;
  }

  // Put user-trained samples first so exact visual matches prefer the user's latest corrections
  const dataset: LeafTrainingSample[] = [...customSamples, ...LEAF_TRAINING_DATASET];
  const linearModel: TrainedLinearModel =
    customSamples.length > 0
      ? trainLinearLeafModel(
          dataset.map((s) => ({
            label: s.plantVillageClass,
            features: s.features,
          }))
        )
      : LEAF_TRAINED_LINEAR_MODEL;

  const classCount = new Set(dataset.map((s) => s.plantVillageClass)).size;
  const lastTrainedAt =
    customSamples.length > 0
      ? customSamples[customSamples.length - 1].trainedAt
      : null;

  cachedSignature = sig;
  cachedBundle = {
    dataset,
    customSamples,
    linearModel,
    baseCount: LEAF_TRAINING_DATASET.length,
    customCount: customSamples.length,
    totalCount: dataset.length,
    classCount,
    lastTrainedAt,
  };
  return cachedBundle;
}

/**
 * Strip heavy image thumbnails when sending custom learned samples to the local Express server
 * so requests stay tiny and instantaneous.
 */
export function serializeCustomSamplesForServer(
  customSamples: CustomLeafSample[]
): Array<Omit<LeafTrainingSample, 'imageUrl'> & { imageUrl: string }> {
  return customSamples.map((s) => ({
    id: s.id,
    fileName: s.fileName,
    imageUrl: '',
    plantVillageClass: s.plantVillageClass,
    crop: s.crop,
    diseaseName: s.diseaseName,
    isHealthy: s.isHealthy,
    features: s.features,
  }));
}

export function exportCustomTrainingBundleJson(): string {
  const samples = loadCustomTrainingSamples();
  return JSON.stringify(
    {
      format: 'plant-health-guard-local-leaf-model-v1',
      exportedAt: new Date().toISOString(),
      sampleCount: samples.length,
      samples,
    },
    null,
    2
  );
}

export function importCustomTrainingBundleJson(jsonText: string): {
  importedCount: number;
  bundle: LocalModelBundle;
} {
  const parsed = JSON.parse(jsonText);
  const rawList: unknown[] = Array.isArray(parsed)
    ? parsed
    : Array.isArray(parsed?.samples)
      ? parsed.samples
      : [];

  const valid = rawList.filter(
    (item): item is CustomLeafSample =>
      Boolean(
        item &&
          typeof (item as CustomLeafSample).plantVillageClass === 'string' &&
          typeof (item as CustomLeafSample).crop === 'string' &&
          typeof (item as CustomLeafSample).diseaseName === 'string' &&
          (item as CustomLeafSample).features &&
          Array.isArray((item as CustomLeafSample).features.hueHist) &&
          (item as CustomLeafSample).features.pathology
      )
  );

  if (valid.length === 0) {
    throw new Error('No valid leaf training samples found in this JSON file.');
  }

  const bundle = addCustomTrainingSamples(
    valid.map((v) => ({
      fileName: v.fileName || 'imported_leaf.jpg',
      thumbnailUrl: v.imageUrl || '',
      plantVillageClass: v.plantVillageClass,
      crop: v.crop,
      diseaseName: v.diseaseName,
      isHealthy: Boolean(v.isHealthy),
      features: v.features,
      source: 'imported',
    }))
  );

  return { importedCount: valid.length, bundle };
}
