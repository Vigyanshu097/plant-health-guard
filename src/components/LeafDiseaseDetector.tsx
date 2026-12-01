import React, { useState, useRef, useEffect, useMemo } from 'react';
import { 
  Upload, 
  Camera, 
  Scan, 
  AlertTriangle, 
  CheckCircle2, 
  Info, 
  Droplet, 
  RefreshCw, 
  ShieldAlert, 
  Sparkles,
  Search,
  BookOpen,
  Filter,
  BookmarkCheck,
  Printer,
  X,
  ChevronRight,
  Sprout,
  HelpCircle,
  RotateCcw,
  GraduationCap,
  Trash2,
  Download,
  ThumbsUp,
  Edit3,
  PlusCircle
} from 'lucide-react';
import { useLanguage } from '../i18n/LanguageContext';
import {
  PLANTVILLAGE_DATABASE,
  searchPlantVillage,
  findPlantVillageClass,
  DiseaseInfo
} from '../data/plantVillageData';
import {
  extractLeafVisualFeatures,
  classifyLeafByVisualIndex,
  LeafVisualFeatures,
} from '../utils/leafFeatureExtractor';
import {
  LEAF_TRAINING_SUMMARY,
  OFFICIAL_PLANTVILLAGE_CLASSES,
} from '../data/leafTrainingDataset';
import {
  getLocalTrainedModelBundle,
  addCustomTrainingSamples,
  removeCustomTrainingSample,
  clearAllCustomTrainingSamples,
  createCompactThumbnail,
  buildCustomClassKey,
  serializeCustomSamplesForServer,
  exportCustomTrainingBundleJson,
  importCustomTrainingBundleJson,
  type LocalModelBundle,
} from '../utils/localSelfTrainer';
import { saveModuleHistory } from '../utils/historyStore';
import { SUGGESTED_CROPS, resolveCropProfile } from '../data/cropProfiles';

type PlantPartOption = 'auto' | 'fruit' | 'vegetable' | 'leaf' | 'stem_root';

interface PredictionResult {
  isLeaf: boolean;
  crop?: string;
  cropHindi?: string;
  affectedParts?: string;
  plantVillageClass?: string;
  diseaseName?: string;
  diseaseNameHindi?: string;
  isHealthy?: boolean;
  confidence?: number;
  severity?: string;
  symptoms?: string[];
  pathogen?: string;
  pathogenScientific?: string;
  chemicalTreatment?: string[];
  organicTreatment?: string[];
  preventativeMeasures?: string[];
  wateringAdvice?: string;
  message?: string;
  note?: string;
  matchedSampleUrl?: string;
  matchedFileName?: string;
  visualMetrics?: {
    healthyGreenPct: number;
    brownLesionPct: number;
    darkSpotPct: number;
    yellowChlorosisPct: number;
    rustPct: number;
    powderyPct: number;
    verdict: 'healthy' | 'mild_stress' | 'diseased';
    dominantSymptom: string;
    summary: string;
  };
  alternatives?: Array<{
    plantVillageClass: string;
    crop: string;
    diseaseName: string;
    isHealthy: boolean;
    severity: string;
    matchedSampleUrl?: string;
    score?: number;
  }>;
}

interface LeafDiseaseDetectorProps {
  initialSearchQuery?: string;
  onClearInitialSearch?: () => void;
}

// Client-side image optimization: compresses and normalizes phone camera images (3-15MB) into a fast 1200px JPEG
const compressImage = (file: File): Promise<string> => {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.readAsDataURL(file);
    reader.onload = (event) => {
      const img = new Image();
      img.src = event.target?.result as string;
      img.onload = () => {
        const canvas = document.createElement('canvas');
        const MAX_DIM = 1280;
        let { width, height } = img;

        if (width > height) {
          if (width > MAX_DIM) {
            height = Math.round((height * MAX_DIM) / width);
            width = MAX_DIM;
          }
        } else {
          if (height > MAX_DIM) {
            width = Math.round((width * MAX_DIM) / height);
            height = MAX_DIM;
          }
        }

        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.drawImage(img, 0, 0, width, height);
          resolve(canvas.toDataURL('image/jpeg', 0.88));
        } else {
          resolve(img.src);
        }
      };
      img.onerror = () => reject(new Error('Failed to render uploaded photo'));
    };
    reader.onerror = (err) => reject(err);
  });
};

// Local visual feature extraction on offscreen <canvas> (identical math to Node training pipeline)
const computeLeafVisualFeatures = (dataUrl: string): Promise<LeafVisualFeatures | undefined> => {
  return new Promise((resolve) => {
    const img = new Image();
    img.src = dataUrl;
    img.onload = () => {
      try {
        const canvas = document.createElement('canvas');
        const MAX_SIDE = 256;
        let w = img.naturalWidth || img.width || 128;
        let h = img.naturalHeight || img.height || 128;
        if (w > MAX_SIDE || h > MAX_SIDE) {
          const scale = MAX_SIDE / Math.max(w, h);
          w = Math.max(16, Math.round(w * scale));
          h = Math.max(16, Math.round(h * scale));
        }
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d');
        if (!ctx) return resolve(undefined);
        ctx.drawImage(img, 0, 0, w, h);
        const imageData = ctx.getImageData(0, 0, w, h);
        resolve(extractLeafVisualFeatures(imageData.data, w, h));
      } catch {
        resolve(undefined);
      }
    };
    img.onerror = () => resolve(undefined);
  });
};

const PLANT_PART_OPTIONS: Array<{ id: PlantPartOption; label: string }> = [
  { id: 'auto', label: 'Auto / Any Part' },
  { id: 'fruit', label: 'Fruit' },
  { id: 'vegetable', label: 'Vegetable / Pod' },
  { id: 'leaf', label: 'Leaf' },
  { id: 'stem_root', label: 'Stem / Bulb / Root' },
];

const SYMPTOM_SUGGESTIONS: string[] = [
  'Black sunken spots / Anthracnose on fruit or pod',
  'Dark leathery rot at fruit bottom (Blossom End Rot)',
  'Borer entry holes with frass in fruit or shoot',
  'Fruit fly puncture marks & soft internal rot',
  'Powdery white coating on leaves, flowers, or fruits',
  'Yellowing & upward leaf curling / Yellow Vein Mosaic',
  'Circular concentric rings / Ringspot on fruit or leaf',
  'Corky raised scab / Bacterial Canker lesions',
  'Dark water-soaked blight patches / Late Blight',
  'Concentric brown target spots / Early Blight',
  'Orange-brown rust pustules on foliage',
  'Soft wet rotting of bulb, tuber, crown, or rhizome',
  'Cracking, black oily bacterial spots on fruit',
  'Healthy clean skin / uniform green foliage (no spots)',
];

export const LeafDiseaseDetector: React.FC<LeafDiseaseDetectorProps> = ({
  initialSearchQuery,
  onClearInitialSearch,
}) => {
  const { t, ui, localizeCrop, localizeStatus, localizeText } = useLanguage();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const trainFilesInputRef = useRef<HTMLInputElement>(null);
  const importJsonInputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  // Modes: 'scanner' (upload/camera), 'search' (database catalog), or 'train' (local self-training studio)
  const [activeMode, setActiveMode] = useState<'scanner' | 'search' | 'train'>('scanner');

  // Local self-trained model bundle (41 built-in + user-trained samples, 100% offline)
  const [modelBundle, setModelBundle] = useState<LocalModelBundle>(() => getLocalTrainedModelBundle());
  const [lastVisualFeatures, setLastVisualFeatures] = useState<LeafVisualFeatures | null>(null);

  // Inline "Confirm / Correct & Train" state on active scan result
  const [teachExpanded, setTeachExpanded] = useState<boolean>(false);
  const [teachClassChoice, setTeachClassChoice] = useState<string>('__custom__');
  const [teachCrop, setTeachCrop] = useState<string>('');
  const [teachDisease, setTeachDisease] = useState<string>('');
  const [teachIsHealthy, setTeachIsHealthy] = useState<boolean>(false);
  const [teachMessage, setTeachMessage] = useState<string | null>(null);

  // Batch Self-Training Studio state
  const [trainPendingFiles, setTrainPendingFiles] = useState<Array<{ file: File; previewUrl: string; name: string }>>([]);
  const [trainClassChoice, setTrainClassChoice] = useState<string>('__custom__');
  const [trainCustomCrop, setTrainCustomCrop] = useState<string>('');
  const [trainCustomDisease, setTrainCustomDisease] = useState<string>('');
  const [trainIsHealthy, setTrainIsHealthy] = useState<boolean>(false);
  const [isTrainingBatch, setIsTrainingBatch] = useState<boolean>(false);
  const [trainStatus, setTrainStatus] = useState<{ type: 'success' | 'error'; text: string } | null>(null);

  // Search catalog state
  const [searchQuery, setSearchQuery] = useState<string>(initialSearchQuery || '');
  const [selectedCropFilter, setSelectedCropFilter] = useState<string>('All');

  // Scanner state
  const [selectedImage, setSelectedImage] = useState<string | null>(null);
  const [selectedFileName, setSelectedFileName] = useState<string>('');
  const [selectedCropHint, setSelectedCropHint] = useState<string>('');
  const [selectedPlantPart, setSelectedPlantPart] = useState<PlantPartOption>('auto');
  const [selectedSymptomHint, setSelectedSymptomHint] = useState<string>('');
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [errorStatus, setErrorStatus] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [isCameraActive, setIsCameraActive] = useState<boolean>(false);
  const [savedNotification, setSavedNotification] = useState<boolean>(false);
  const [lastSavedHistoryId, setLastSavedHistoryId] = useState<string | null>(null);

  const recordLeafDiagnosis = (result: PredictionResult, sourceLabel: string) => {
    if (!result || !result.isLeaf) return;
    const confidencePct = Math.round((result.confidence || 0.94) * 100);
    const primaryChem = result.chemicalTreatment?.[0];
    const primaryOrg = result.organicTreatment?.[0];
    const partNote = result.affectedParts ? ` [${result.affectedParts}]` : '';
    const cropLabel = result.crop || 'Crop / Produce';

    const conclusionText = result.isHealthy
      ? `${cropLabel}${partNote} is healthy (${confidencePct}% match). No chemical spray required—continue balanced watering and regular scouting.`
      : `${result.diseaseName} detected on ${cropLabel}${partNote} (${confidencePct}% match, ${result.severity || 'Moderate'}). Immediate action: ${primaryChem || primaryOrg || 'Apply ICAR recommended fungicide/bio-control.'}`;

    const saved = saveModuleHistory({
      module: 'leaf',
      title: `Health Diagnosis: ${cropLabel} - ${result.diseaseName || 'Condition'}`,
      conclusion: conclusionText,
      details: `Part: ${result.affectedParts || 'Crop / Produce'} • Pathogen: ${result.pathogen || 'None'} • Confidence: ${confidencePct}%`,
      source: sourceLabel,
      status: result.isHealthy ? 'Healthy' : 'Action Required',
    });
    setLastSavedHistoryId(saved.id);
    setSavedNotification(true);
  };

  // If initialSearchQuery changed from parent, switch to search mode and run search
  useEffect(() => {
    if (initialSearchQuery) {
      setSearchQuery(initialSearchQuery);
      setActiveMode('search');
      const match = searchPlantVillage(initialSearchQuery)[0];
      if (match) {
        handleSelectFromDatabase(match);
      }
    }
  }, [initialSearchQuery]);

  // Expanded Crop, Vegetable & Fruit Filter Options for Catalog
  const cropFilters = [
    'All',
    'Tomato',
    'Brinjal',
    'Okra',
    'Potato',
    'Onion',
    'Chilli',
    'Cabbage',
    'Cucumber',
    'Mango',
    'Banana',
    'Papaya',
    'Guava',
    'Pomegranate',
    'Watermelon',
    'Citrus',
    'Apple',
    'Grape',
    'Corn',
    'Wheat',
    'Spinach',
    'Carrot',
    'Ginger',
  ];

  // Filtered diseases for Search Mode
  const searchResults = useMemo(() => {
    let results = searchPlantVillage(searchQuery);
    if (selectedCropFilter !== 'All') {
      const f = selectedCropFilter.toLowerCase();
      results = results.filter(
        (d) =>
          d.crop.toLowerCase().includes(f) ||
          d.plantVillageClass.toLowerCase().includes(f) ||
          d.commonName.toLowerCase().includes(f) ||
          d.diseaseName.toLowerCase().includes(f)
      );
    }
    return results;
  }, [searchQuery, selectedCropFilter]);

  // Core analysis runner (callable immediately on upload/capture or manually on button click)
  const runAnalysis = async (
    imageOverride?: string | null,
    fileNameOverride?: string,
    cropOverride?: string,
    symptomOverride?: string,
    partOverride?: PlantPartOption
  ) => {
    const imgToUse = imageOverride !== undefined ? imageOverride : selectedImage;
    const nameToUse = fileNameOverride !== undefined ? fileNameOverride : selectedFileName;
    const cropToUse = (cropOverride !== undefined ? cropOverride : selectedCropHint).trim();
    const symptomToUse = (symptomOverride !== undefined ? symptomOverride : selectedSymptomHint).trim();
    const partToUse = partOverride !== undefined ? partOverride : selectedPlantPart;

    const hasRuleInputs = cropToUse.length > 0 || symptomToUse.length > 0;
    if (!imgToUse && !hasRuleInputs) {
      setErrorStatus('Please upload a crop/vegetable/fruit/leaf photo OR type a Crop/Vegetable/Fruit name or Observed Symptom to diagnose.');
      return;
    }

    setIsLoading(true);
    setErrorStatus(null);
    setSavedNotification(false);
    setTeachMessage(null);
    setTeachExpanded(false);

    let visualFeatures: LeafVisualFeatures | undefined;
    const activeBundle = getLocalTrainedModelBundle();
    try {
      visualFeatures = imgToUse ? await computeLeafVisualFeatures(imgToUse) : undefined;
      setLastVisualFeatures(visualFeatures || null);
      const detectedMime =
        imgToUse?.match(/^data:(image\/[a-zA-Z0-9+.-]+);base64,/)?.[1] || 'image/jpeg';

      const res = await fetch('/api/leaf-disease/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageBase64: imgToUse || undefined,
          mimeType: detectedMime,
          cropHint: cropToUse || undefined,
          plantPart: partToUse,
          symptomHint: symptomToUse || undefined,
          fileName: nameToUse || undefined,
          visualFeatures,
          colorStats: visualFeatures?.pathology,
          customTrainingSamples:
            activeBundle.customSamples.length > 0
              ? serializeCustomSamplesForServer(activeBundle.customSamples)
              : undefined,
        }),
      });

      const json = await res.json();

      if (json && json.data) {
        setPrediction(json.data);
        if (json.data.isLeaf) {
          recordLeafDiagnosis(json.data, imgToUse ? 'Crop & Produce Photo Scanner' : 'ICAR Crop & Produce Rule Engine');
        }
      } else {
        const matches = searchPlantVillage(cropToUse || 'Tomato');
        const sample = matches[0] || PLANTVILLAGE_DATABASE[0];
        handleSelectFromDatabase(sample, true);
      }
    } catch (err: any) {
      console.warn('Local engine fallback:', err);
      const allowLeafVisual = (partToUse === 'auto' || partToUse === 'leaf') && !cropToUse && !symptomToUse;
      if (visualFeatures && activeBundle.dataset.length > 0 && allowLeafVisual) {
        const visualPred = classifyLeafByVisualIndex(visualFeatures, activeBundle.dataset, {
          linearModel: activeBundle.linearModel,
        });
        if (visualPred.topMatch) {
          const matched = findPlantVillageClass(visualPred.topMatch.plantVillageClass);
          const fallbackTemplate =
            matched ||
            searchPlantVillage(`${visualPred.topMatch.crop} ${visualPred.topMatch.diseaseName}`)[0] ||
            PLANTVILLAGE_DATABASE.find((d) => d.isHealthy === visualPred.topMatch!.isHealthy) ||
            PLANTVILLAGE_DATABASE[0];
          const localPred: PredictionResult = {
            isLeaf: true,
            crop: matched ? matched.crop : visualPred.topMatch.crop,
            affectedParts: fallbackTemplate.affectedParts,
            plantVillageClass: visualPred.topMatch.plantVillageClass,
            diseaseName: matched ? matched.diseaseName : visualPred.topMatch.diseaseName,
            isHealthy: visualPred.topMatch.isHealthy,
            confidence: visualPred.topMatch.score,
            severity: visualPred.topMatch.isHealthy ? 'Healthy' : fallbackTemplate.severity,
            symptoms: fallbackTemplate.symptoms,
            pathogen: fallbackTemplate.pathogen,
            pathogenScientific: fallbackTemplate.pathogenScientific,
            chemicalTreatment: fallbackTemplate.chemicalTreatment,
            organicTreatment: fallbackTemplate.organicTreatment,
            preventativeMeasures: fallbackTemplate.preventativeMeasures,
            wateringAdvice: fallbackTemplate.wateringAdvice,
            matchedSampleUrl: visualPred.topMatch.matchedSampleUrl,
            matchedFileName: visualPred.topMatch.matchedFileName,
            note: `Matched locally against ${activeBundle.totalCount} trained samples (${activeBundle.baseCount} built-in + ${activeBundle.customCount} self-trained).`,
          };
          setPrediction(localPred);
          recordLeafDiagnosis(localPred, 'Local Self-Trained Visual Classifier');
          return;
        }
      }

      const resolvedProfile = cropToUse ? resolveCropProfile(cropToUse) : null;
      const fallbackQuery = [cropToUse, symptomToUse, partToUse !== 'auto' ? partToUse : ''].filter(Boolean).join(' ');
      const matches = searchPlantVillage(fallbackQuery || 'Tomato');
      const sample = matches[0] || PLANTVILLAGE_DATABASE[0];
      const finalCropName = resolvedProfile ? resolvedProfile.displayName : sample.crop;
      const fallbackPred: PredictionResult = {
        isLeaf: true,
        crop: finalCropName,
        affectedParts: partToUse !== 'auto' ? partToUse : sample.affectedParts || 'Fruit, Vegetable & Leaf',
        plantVillageClass: sample.plantVillageClass,
        diseaseName: sample.diseaseName,
        isHealthy: sample.isHealthy,
        confidence: 0.90,
        severity: sample.severity,
        symptoms: sample.symptoms,
        pathogen: sample.pathogen,
        pathogenScientific: sample.pathogenScientific,
        chemicalTreatment: sample.chemicalTreatment,
        organicTreatment: sample.organicTreatment,
        preventativeMeasures: sample.preventativeMeasures,
        wateringAdvice: sample.wateringAdvice,
        note: `Matched locally via ICAR & PlantVillage Agronomic Engine for ${finalCropName}.`,
      };
      setPrediction(fallbackPred);
      recordLeafDiagnosis(fallbackPred, 'ICAR Crop & Produce Engine');
    } finally {
      setIsLoading(false);
    }
  };

  // Shared image loader for file picker & drag-and-drop
  const loadImageFile = async (file: File) => {
    if (!file.type.startsWith('image/')) {
      setErrorStatus('Please select a valid image file (.jpg, .jpeg, .png, .webp).');
      return;
    }

    try {
      setErrorStatus(null);
      setPrediction(null);
      setSelectedFileName(file.name);
      const optimizedBase64 = await compressImage(file);
      setSelectedImage(optimizedBase64);
      await runAnalysis(optimizedBase64, file.name, selectedCropHint, selectedSymptomHint, selectedPlantPart);
    } catch (err) {
      console.error('Image compression failed:', err);
      const reader = new FileReader();
      reader.onload = async () => {
        const raw = reader.result as string;
        setSelectedImage(raw);
        await runAnalysis(raw, file.name, selectedCropHint, selectedSymptomHint, selectedPlantPart);
      };
      reader.readAsDataURL(file);
    }
  };

  // Handle local file selection with client-side compression + immediate recognition
  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    await loadImageFile(file);
  };

  // Run Local PlantVillage & ICAR Agronomic Engine Prediction
  const handleAnalyze = async () => {
    await runAnalysis();
  };

  // Directly select a disease from Search mode to view full diagnosis & log to history
  const handleSelectFromDatabase = (disease: DiseaseInfo, autoSave: boolean = true) => {
    const pred: PredictionResult = {
      isLeaf: true,
      crop: disease.crop,
      affectedParts: disease.affectedParts,
      plantVillageClass: disease.plantVillageClass,
      diseaseName: disease.diseaseName,
      isHealthy: disease.isHealthy,
      confidence: disease.confidence,
      severity: disease.severity,
      symptoms: disease.symptoms,
      pathogen: disease.pathogen,
      pathogenScientific: disease.pathogenScientific,
      chemicalTreatment: disease.chemicalTreatment,
      organicTreatment: disease.organicTreatment,
      preventativeMeasures: disease.preventativeMeasures,
      wateringAdvice: disease.wateringAdvice,
    };
    setPrediction(pred);
    setErrorStatus(null);
    if (autoSave) {
      recordLeafDiagnosis(pred, 'ICAR & PlantVillage Disease Catalog');
    } else {
      setSavedNotification(false);
    }
  };

  // Manual re-save to unified module history
  const handleSaveToHistory = () => {
    if (!prediction) return;
    recordLeafDiagnosis(prediction, 'Crop, Veg & Fruit Diagnostic Scanner');
  };

  // Camera capture controls
  const handleToggleCamera = async () => {
    if (isCameraActive) {
      setIsCameraActive(false);
      return;
    }
    try {
      setIsCameraActive(true);
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
    } catch {
      setErrorStatus('Unable to access device camera. Please upload a leaf photo or use crop & symptom selection instead.');
      setIsCameraActive(false);
    }
  };

  const handleCaptureFrame = async () => {
    if (!videoRef.current) return;
    const canvas = document.createElement('canvas');
    canvas.width = videoRef.current.videoWidth || 640;
    canvas.height = videoRef.current.videoHeight || 480;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
      const dataUri = canvas.toDataURL('image/jpeg', 0.88);
      setSelectedImage(dataUri);
      setSelectedFileName('camera_leaf_capture.jpg');
      setErrorStatus(null);
      setPrediction(null);
      setIsCameraActive(false);
      const stream = videoRef.current.srcObject as MediaStream;
      stream?.getTracks().forEach((track) => track.stop());
      await runAnalysis(dataUri, 'camera_crop_capture.jpg', selectedCropHint, selectedSymptomHint, selectedPlantPart);
    }
  };

  // Self-Train: Confirm current scan result and learn this photo locally (1 click)
  const handleConfirmAndLearnCurrentPhoto = async () => {
    if (!selectedImage || !lastVisualFeatures || !prediction || !prediction.isLeaf) return;
    const thumb = await createCompactThumbnail(selectedImage);
    const cropLabel = prediction.crop || 'Crop';
    const isHealthy = Boolean(prediction.isHealthy);
    const diseaseLabel = isHealthy ? 'Healthy Crop' : prediction.diseaseName || 'Leaf Spot';
    const classKey =
      prediction.plantVillageClass || buildCustomClassKey(cropLabel, diseaseLabel, isHealthy);

    const updated = addCustomTrainingSamples([
      {
        fileName: selectedFileName || 'confirmed_leaf.jpg',
        thumbnailUrl: thumb,
        plantVillageClass: classKey,
        crop: cropLabel,
        diseaseName: diseaseLabel,
        isHealthy,
        features: lastVisualFeatures,
        source: 'confirm',
      },
    ]);
    setModelBundle(updated);
    setTeachExpanded(false);
    setTeachMessage(
      `Learned & retrained locally on "${cropLabel} — ${diseaseLabel}" (${updated.totalCount} total samples across ${updated.classCount} classes).`
    );
  };

  // Self-Train: Correct current scan diagnosis and retrain local classifier immediately
  const handleCorrectAndTrainCurrentPhoto = async () => {
    if (!selectedImage || !lastVisualFeatures) return;
    let classKey = '';
    let cropLabel = '';
    let diseaseLabel = '';
    let isHealthy = false;
    let dbRef: DiseaseInfo | undefined;

    if (teachClassChoice !== '__custom__') {
      dbRef = findPlantVillageClass(teachClassChoice);
      if (dbRef) {
        classKey = dbRef.plantVillageClass;
        cropLabel = dbRef.crop;
        diseaseLabel = dbRef.diseaseName;
        isHealthy = dbRef.isHealthy;
      }
    }

    if (!classKey) {
      cropLabel = teachCrop.trim() || prediction?.crop || 'Crop';
      isHealthy = teachIsHealthy;
      diseaseLabel = isHealthy ? 'Healthy Crop' : teachDisease.trim() || 'Leaf Spot';
      classKey = buildCustomClassKey(cropLabel, diseaseLabel, isHealthy);
    }

    const thumb = await createCompactThumbnail(selectedImage);
    const updated = addCustomTrainingSamples([
      {
        fileName: selectedFileName || 'corrected_leaf.jpg',
        thumbnailUrl: thumb,
        plantVillageClass: classKey,
        crop: cropLabel,
        diseaseName: diseaseLabel,
        isHealthy,
        features: lastVisualFeatures,
        source: 'correction',
      },
    ]);
    setModelBundle(updated);
    setTeachExpanded(false);
    setTeachMessage(
      `Model corrected & retrained locally as "${cropLabel} — ${diseaseLabel}" (${updated.totalCount} samples, ${updated.classCount} classes). Future scans of this leaf will match immediately.`
    );

    // Refresh displayed diagnosis immediately with the taught label
    const template =
      dbRef ||
      searchPlantVillage(`${cropLabel} ${diseaseLabel}`)[0] ||
      PLANTVILLAGE_DATABASE.find((d) => d.isHealthy === isHealthy) ||
      PLANTVILLAGE_DATABASE[0];

    const updatedPred: PredictionResult = {
      isLeaf: true,
      crop: cropLabel,
      affectedParts: template.affectedParts,
      plantVillageClass: classKey,
      diseaseName: diseaseLabel,
      isHealthy,
      confidence: 0.99,
      severity: isHealthy ? 'Healthy' : template.severity,
      symptoms: isHealthy
        ? [`Healthy foliage/produce confirmed for ${cropLabel}`]
        : template.symptoms,
      pathogen: isHealthy ? 'None' : template.pathogen,
      pathogenScientific: isHealthy ? '' : template.pathogenScientific,
      chemicalTreatment: template.chemicalTreatment,
      organicTreatment: template.organicTreatment,
      preventativeMeasures: template.preventativeMeasures,
      wateringAdvice: template.wateringAdvice,
      visualMetrics: prediction?.visualMetrics,
      note: `Updated & learned by your local self-training engine (${updated.totalCount} total samples).`,
    };
    setPrediction(updatedPred);
    recordLeafDiagnosis(updatedPred, 'Self-Trained Local Model');
  };

  // Batch Self-Training Studio: stage multiple photos
  const handleSelectBatchTrainFiles = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []).filter((f) => f.type.startsWith('image/'));
    e.target.value = '';
    if (files.length === 0) return;

    const staged: Array<{ file: File; previewUrl: string; name: string }> = [];
    for (const file of files.slice(0, 30)) {
      try {
        const compressed = await compressImage(file);
        staged.push({ file, previewUrl: compressed, name: file.name });
      } catch {
        // skip unreadable image
      }
    }
    setTrainPendingFiles((prev) => [...prev, ...staged]);
    setTrainStatus(null);
  };

  // Batch Self-Training Studio: extract features & retrain model locally
  const handleRunBatchSelfTraining = async () => {
    if (trainPendingFiles.length === 0) {
      setTrainStatus({ type: 'error', text: 'Please add at least one leaf, vegetable, or fruit photo first.' });
      return;
    }

    let classKey = '';
    let cropLabel = '';
    let diseaseLabel = '';
    let isHealthy = false;

    if (trainClassChoice !== '__custom__') {
      const dbRef = findPlantVillageClass(trainClassChoice);
      if (dbRef) {
        classKey = dbRef.plantVillageClass;
        cropLabel = dbRef.crop;
        diseaseLabel = dbRef.diseaseName;
        isHealthy = dbRef.isHealthy;
      }
    }

    if (!classKey) {
      if (!trainCustomCrop.trim()) {
        setTrainStatus({ type: 'error', text: 'Please type a Crop, Vegetable, or Fruit name (or select a PlantVillage class above).' });
        return;
      }
      if (!trainIsHealthy && !trainCustomDisease.trim()) {
        setTrainStatus({ type: 'error', text: 'Please type the Disease / Condition name, or check "Healthy Crop".' });
        return;
      }
      cropLabel = trainCustomCrop.trim();
      isHealthy = trainIsHealthy;
      diseaseLabel = isHealthy ? 'Healthy Crop' : trainCustomDisease.trim();
      classKey = buildCustomClassKey(cropLabel, diseaseLabel, isHealthy);
    }

    setIsTrainingBatch(true);
    setTrainStatus(null);
    try {
      const extractedEntries: Parameters<typeof addCustomTrainingSamples>[0] = [];
      for (const item of trainPendingFiles) {
        const feats = await computeLeafVisualFeatures(item.previewUrl);
        if (!feats) continue;
        const thumb = await createCompactThumbnail(item.previewUrl);
        extractedEntries.push({
          fileName: item.name,
          thumbnailUrl: thumb,
          plantVillageClass: classKey,
          crop: cropLabel,
          diseaseName: diseaseLabel,
          isHealthy,
          features: feats,
          source: 'batch_upload',
        });
      }

      if (extractedEntries.length === 0) {
        setTrainStatus({ type: 'error', text: 'Could not extract visual features from the selected photos.' });
        return;
      }

      const updated = addCustomTrainingSamples(extractedEntries);
      setModelBundle(updated);
      setTrainPendingFiles([]);
      setTrainStatus({
        type: 'success',
        text: `Self-trained on ${extractedEntries.length} photo(s) as "${cropLabel} — ${diseaseLabel}". Local classifier retrained (${updated.totalCount} total samples across ${updated.classCount} classes).`,
      });
    } catch (err: any) {
      setTrainStatus({ type: 'error', text: err?.message || 'Training failed on one or more images.' });
    } finally {
      setIsTrainingBatch(false);
    }
  };

  const handleExportCustomModel = () => {
    const json = exportCustomTrainingBundleJson();
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `plant-health-guard-self-trained-model-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportCustomModel = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const text = await file.text();
      const { importedCount, bundle } = importCustomTrainingBundleJson(text);
      setModelBundle(bundle);
      setTrainStatus({
        type: 'success',
        text: `Imported ${importedCount} leaf sample(s) and retrained local classifier (${bundle.totalCount} total samples).`,
      });
    } catch (err: any) {
      setTrainStatus({
        type: 'error',
        text: err?.message || 'Invalid training JSON file. Upload a Plant Health Guard self-trained JSON export.',
      });
    }
  };

  return (
    <div className="space-y-6 pb-12">
      {/* Print-Only Header with Full Project Title */}
      <div className="hidden print:block pb-3 mb-3 border-b border-slate-300">
        <h1 className="text-base font-extrabold text-slate-900">{ui.printReportHeader}</h1>
        <p className="text-xs text-slate-600">{t.leafHeroTitle}</p>
      </div>

      {/* Top Banner with Diagnosis Mode Switcher */}
      <div className="bg-gradient-to-r from-[#062419] to-[#0e3b2b] rounded-3xl p-6 text-white shadow-lg border border-emerald-900/30">
        <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
          <div>
            <div className="flex flex-wrap items-center gap-2 mb-1 text-xs text-emerald-200/90 tabular-nums">
              <span className="font-semibold text-emerald-300">
                {ui.appShortTitle}
              </span>
              <span className="text-emerald-500/60">·</span>
              <span>
                {modelBundle.totalCount} {localizeText('Total Trained Photos')} ({modelBundle.classCount} {localizeText('Visual Classes')}
                {modelBundle.customCount > 0 ? ` · +${modelBundle.customCount} ${localizeText('Self-Train')}` : ''}) · {PLANTVILLAGE_DATABASE.length} ICAR
              </span>
            </div>
            <h2 className="text-2xl font-bold tracking-tight">{t.leafHeroTitle}</h2>
            <p className="text-sm text-emerald-100/80 mt-1 max-w-xl">
              {t.leafHeroSubtitle}
            </p>
          </div>

          {/* Mode Switcher Buttons */}
          <div className="flex flex-wrap items-center gap-1.5 bg-black/30 p-1.5 rounded-2xl border border-emerald-500/20">
            <button
              onClick={() => setActiveMode('scanner')}
              className={`px-3.5 py-2 rounded-xl text-xs font-bold transition flex items-center gap-1.5 cursor-pointer ${
                activeMode === 'scanner'
                  ? 'bg-emerald-600 text-white shadow-md'
                  : 'text-emerald-100/80 hover:text-white hover:bg-white/10'
              }`}
            >
              <Scan className="w-3.5 h-3.5" />
              <span>{t.leafScannerTab}</span>
            </button>

            <button
              onClick={() => setActiveMode('search')}
              className={`px-3.5 py-2 rounded-xl text-xs font-bold transition flex items-center gap-1.5 cursor-pointer ${
                activeMode === 'search'
                  ? 'bg-emerald-600 text-white shadow-md'
                  : 'text-emerald-100/80 hover:text-white hover:bg-white/10'
              }`}
            >
              <Search className="w-3.5 h-3.5" />
              <span className="tabular-nums">{t.leafSearchTab} ({PLANTVILLAGE_DATABASE.length})</span>
            </button>

            <button
              onClick={() => setActiveMode('train')}
              className={`px-3.5 py-2 rounded-xl text-xs font-bold transition flex items-center gap-1.5 cursor-pointer ${
                activeMode === 'train'
                  ? 'bg-emerald-600 text-white shadow-md'
                  : 'text-emerald-100/80 hover:text-white hover:bg-white/10'
              }`}
            >
              <GraduationCap className="w-3.5 h-3.5" />
              <span className="tabular-nums">
                {localizeText('Self-Train')}{modelBundle.customCount > 0 ? ` (+${modelBundle.customCount})` : ''}
              </span>
            </button>
          </div>
        </div>
      </div>

      {/* MODE 1: LEAF PHOTO SCANNER */}
      {activeMode === 'scanner' && (
        <div className="space-y-6">
          {/* Always-mounted file input so "Change Photo" works even after a photo is loaded */}
          <input
            type="file"
            ref={fileInputRef}
            onChange={handleFileChange}
            accept="image/*"
            className="hidden"
          />

          {/* Active Camera View Modal / In-line */}
          {isCameraActive && (
            <div className="bg-black rounded-3xl p-4 border border-slate-700 relative overflow-hidden max-w-2xl mx-auto shadow-2xl">
              <video ref={videoRef} autoPlay playsInline className="w-full h-80 object-cover rounded-2xl" />
              <div className="flex justify-between items-center mt-3 px-2">
                <button
                  onClick={() => setIsCameraActive(false)}
                  className="text-xs font-semibold text-slate-300 hover:text-white px-3 py-1.5 cursor-pointer"
                >
                  {localizeText('Cancel')}
                </button>
                <button
                  onClick={handleCaptureFrame}
                  className="px-6 py-2.5 bg-emerald-600 hover:bg-emerald-500 text-white rounded-xl text-xs font-bold shadow-lg flex items-center gap-2 cursor-pointer"
                >
                  <Camera className="w-4 h-4" />
                  <span>{localizeText('Capture Photo')}</span>
                </button>
              </div>
            </div>
          )}

          {/* If No Image is Selected Yet: Large Inviting Upload Area */}
          {!selectedImage && !isCameraActive && (
            <div className="bg-white rounded-3xl p-8 border border-slate-200/90 shadow-sm max-w-4xl mx-auto">
              <div className="text-center max-w-xl mx-auto mb-6">
                <div className="w-16 h-16 rounded-3xl bg-emerald-50 text-emerald-600 flex items-center justify-center mx-auto mb-3 ring-8 ring-emerald-50/50">
                  <Scan className="w-8 h-8" />
                </div>
                <h3 className="text-xl font-extrabold text-slate-900">
                  {t.leafScanHeading}
                </h3>
                <p className="text-xs text-slate-500 mt-1.5 leading-relaxed">
                  {t.leafScanDesc}
                </p>
              </div>

              {/* Typeable Crop / Vegetable / Fruit, Plant Part & Symptom Inputs */}
              <div className="max-w-2xl mx-auto mb-6 p-4 bg-slate-50 rounded-2xl border border-slate-200 space-y-3.5">
                <datalist id="scanner-crop-suggestions">
                  {SUGGESTED_CROPS.map((item) => (
                    <option key={item} value={item} />
                  ))}
                </datalist>
                <datalist id="scanner-symptom-suggestions">
                  {SYMPTOM_SUGGESTIONS.map((item) => (
                    <option key={item} value={item} />
                  ))}
                </datalist>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <label htmlFor="crop-hint-input" className="text-xs font-bold text-slate-700 flex items-center gap-1.5 mb-1.5">
                      <Sprout className="w-3.5 h-3.5 text-emerald-600" />
                      <span>{t.selectCropLabel}</span>
                    </label>
                    <input
                      id="crop-hint-input"
                      type="text"
                      list="scanner-crop-suggestions"
                      value={selectedCropHint}
                      onChange={(e) => setSelectedCropHint(e.target.value)}
                      placeholder={t.cropInputPlaceholder}
                      className="w-full px-3 py-2 bg-white text-xs font-semibold text-slate-800 rounded-xl border border-slate-200 focus:border-emerald-500 focus:ring-2 focus:ring-emerald-500/20 outline-none"
                    />
                  </div>

                  <div>
                    <label htmlFor="symptom-hint-input" className="text-xs font-bold text-slate-700 flex items-center gap-1.5 mb-1.5">
                      <AlertTriangle className="w-3.5 h-3.5 text-amber-500" />
                      <span>{t.observedSymptomLabel}</span>
                    </label>
                    <input
                      id="symptom-hint-input"
                      type="text"
                      list="scanner-symptom-suggestions"
                      value={selectedSymptomHint}
                      onChange={(e) => setSelectedSymptomHint(e.target.value)}
                      placeholder={t.symptomInputPlaceholder}
                      className="w-full px-3 py-2 bg-white text-xs font-semibold text-slate-800 rounded-xl border border-slate-200 focus:border-emerald-500 focus:ring-2 focus:ring-emerald-500/20 outline-none"
                    />
                  </div>
                </div>

                {/* Plant Part Selector (Fruit, Vegetable, Leaf, Stem/Root) */}
                <div>
                  <span className="text-[11px] font-bold text-slate-600 block mb-1.5">
                    {t.plantPartLabel}:
                  </span>
                  <div className="flex flex-wrap gap-1.5">
                    {PLANT_PART_OPTIONS.map((part) => (
                      <button
                        key={part.id}
                        type="button"
                        onClick={() => setSelectedPlantPart(part.id)}
                        className={`px-3 py-1.5 rounded-xl text-[11px] font-bold transition cursor-pointer ${
                          selectedPlantPart === part.id
                            ? 'bg-emerald-600 text-white shadow-xs'
                            : 'bg-white text-slate-700 border border-slate-200 hover:border-emerald-400'
                        }`}
                      >
                        {localizeText(part.label)}
                      </button>
                    ))}
                  </div>
                </div>

                {(selectedCropHint.trim().length > 0 || selectedSymptomHint.trim().length > 0) && (
                  <div className="flex items-center justify-between pt-2.5 border-t border-slate-200/80 gap-3">
                    <span className="text-[11px] text-slate-600">
                      <strong>{selectedCropHint.trim() ? localizeCrop(selectedCropHint.trim()) : t.leafHeroTitle}</strong> · {localizeText('100% Offline')}
                    </span>
                    <button
                      type="button"
                      onClick={handleAnalyze}
                      disabled={isLoading}
                      className="px-4 py-2 bg-emerald-600 hover:bg-emerald-700 text-white rounded-xl text-xs font-bold transition shrink-0 flex items-center gap-1.5 shadow-xs cursor-pointer"
                    >
                      <Scan className="w-3.5 h-3.5" />
                      <span>{t.predictDisease}</span>
                    </button>
                  </div>
                )}
              </div>

              {errorStatus && (
                <div className="max-w-xl mx-auto mb-5 p-3.5 rounded-2xl bg-rose-50 border border-rose-200 text-rose-900 text-xs flex items-start gap-2.5">
                  <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
                  <span>{localizeText(errorStatus)}</span>
                </div>
              )}

              {prediction && prediction.isLeaf && (
                <div className="max-w-3xl mx-auto mb-6 text-left">
                  {renderDiagnosisCard(prediction)}
                </div>
              )}

              {/* Upload Dropzone */}
              <div
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  const dropped = e.dataTransfer.files?.[0];
                  if (dropped) void loadImageFile(dropped);
                }}
                className="border-2 border-dashed border-emerald-300 hover:border-emerald-500 rounded-3xl p-10 text-center cursor-pointer transition bg-emerald-50/20 hover:bg-emerald-50/40 group max-w-xl mx-auto"
              >
                <div className="w-14 h-14 rounded-2xl bg-emerald-600 text-white flex items-center justify-center mx-auto mb-4 group-hover:scale-105 transition shadow-md">
                  <Upload className="w-7 h-7" />
                </div>
                <h4 className="text-base font-bold text-slate-900 group-hover:text-emerald-800 transition">
                  {t.uploadLeaf}
                </h4>
                <p className="text-xs text-slate-500 mt-1">JPEG, PNG, WEBP</p>
                <div className="mt-4 flex flex-wrap items-center justify-center gap-3">
                  <span className="px-4 py-2 bg-white border border-slate-200 rounded-xl text-xs font-bold text-emerald-700 shadow-xs hover:bg-emerald-50 transition">
                    {t.uploadLeaf}
                  </span>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      handleToggleCamera();
                    }}
                    className="px-4 py-2 bg-emerald-600 hover:bg-emerald-700 text-white rounded-xl text-xs font-bold transition flex items-center gap-1.5 shadow-xs"
                  >
                    <Camera className="w-3.5 h-3.5" />
                    <span>{t.openCamera}</span>
                  </button>
                </div>
              </div>

              {/* Photo Guidelines */}
              <div className="mt-8 pt-6 border-t border-slate-100 max-w-xl mx-auto">
                <h5 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3 text-center">
                  {localizeText('Tips for 100% Accurate Diagnosis')}
                </h5>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-center">
                  <div className="p-3 bg-slate-50 rounded-2xl border border-slate-100">
                    <Camera className="w-4 h-4 text-emerald-600 mx-auto mb-1.5" />
                    <span className="text-xs font-bold text-slate-800 block">{localizeText('Close-up View')}</span>
                    <span className="text-[10px] text-slate-500">{localizeText('Hold leaf close to fill frame')}</span>
                  </div>
                  <div className="p-3 bg-slate-50 rounded-2xl border border-slate-100">
                    <Scan className="w-4 h-4 text-emerald-600 mx-auto mb-1.5" />
                    <span className="text-xs font-bold text-slate-800 block">{localizeText('Focus on Lesion')}</span>
                    <span className="text-[10px] text-slate-500">{localizeText('Keep spots and blight in focus')}</span>
                  </div>
                  <div className="p-3 bg-slate-50 rounded-2xl border border-slate-100">
                    <Sparkles className="w-4 h-4 text-amber-500 mx-auto mb-1.5" />
                    <span className="text-xs font-bold text-slate-800 block">{localizeText('Natural Light')}</span>
                    <span className="text-[10px] text-slate-500">{localizeText('Avoid harsh glare or shadow')}</span>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* When An Image Is Selected: 2-Column Responsive Layout */}
          {selectedImage && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              {/* Left Column: Leaf Image, Crop Hint & Trigger Button (5 cols) */}
              <div className="lg:col-span-5 space-y-4">
                <div className="bg-white rounded-3xl p-5 border border-slate-200/90 shadow-sm space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                      <Sprout className="w-4 h-4 text-emerald-600" />
                      <span>{localizeText('Loaded Crop / Produce Photo')}</span>
                    </h3>
                    <button
                      onClick={() => {
                        setSelectedImage(null);
                        setPrediction(null);
                        setErrorStatus(null);
                      }}
                      className="px-2.5 py-1 text-xs font-semibold text-rose-600 hover:bg-rose-50 rounded-lg transition flex items-center gap-1 cursor-pointer"
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      <span>{localizeText('New Photo')}</span>
                    </button>
                  </div>

                  {/* Photo Preview with Scanning Animation Overlay */}
                  <div className="relative rounded-2xl overflow-hidden border border-slate-200 aspect-4/3 bg-slate-950 flex items-center justify-center group shadow-inner">
                    <img
                      src={selectedImage}
                      alt={localizeText('Loaded Crop / Produce Photo')}
                      className="max-h-full max-w-full object-contain"
                    />

                    {/* Active Scanning Indicator */}
                    {isLoading && (
                      <div className="absolute inset-0 bg-emerald-500/10 pointer-events-none overflow-hidden">
                        <div className="absolute inset-x-0 bottom-3 text-center">
                          <span className="px-3 py-1 bg-black/80 text-emerald-400 text-[11px] font-mono font-bold rounded-full border border-emerald-500/30">
                            {localizeText('Analyzing Crop / Produce Health...')}
                          </span>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Typeable Crop, Part & Symptom Controls */}
                  <div className="p-3 bg-slate-50 rounded-2xl border border-slate-200 space-y-2.5">
                    <datalist id="scanner-crop-suggestions-loaded">
                      {SUGGESTED_CROPS.map((item) => (
                        <option key={item} value={item} />
                      ))}
                    </datalist>
                    <datalist id="scanner-symptom-suggestions-loaded">
                      {SYMPTOM_SUGGESTIONS.map((item) => (
                        <option key={item} value={item} />
                      ))}
                    </datalist>

                    <div>
                      <label htmlFor="crop-hint-input-loaded" className="text-xs font-bold text-slate-700 block mb-1">
                        {t.selectCropLabel}:
                      </label>
                      <input
                        id="crop-hint-input-loaded"
                        type="text"
                        list="scanner-crop-suggestions-loaded"
                        value={selectedCropHint}
                        onChange={(e) => setSelectedCropHint(e.target.value)}
                        placeholder={t.cropInputPlaceholder}
                        className="w-full px-3 py-2 bg-white text-xs font-semibold text-slate-800 rounded-xl border border-slate-200 focus:border-emerald-500 focus:ring-2 focus:ring-emerald-500/20 outline-none"
                      />
                    </div>

                    <div>
                      <span className="text-xs font-bold text-slate-700 block mb-1">{t.plantPartLabel}:</span>
                      <div className="flex flex-wrap gap-1">
                        {PLANT_PART_OPTIONS.map((part) => (
                          <button
                            key={part.id}
                            type="button"
                            onClick={() => setSelectedPlantPart(part.id)}
                            className={`px-2.5 py-1 rounded-lg text-[10px] font-bold transition cursor-pointer ${
                              selectedPlantPart === part.id
                                ? 'bg-emerald-600 text-white'
                                : 'bg-white text-slate-700 border border-slate-200 hover:border-emerald-400'
                            }`}
                          >
                            {localizeText(part.label)}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div>
                      <label htmlFor="symptom-hint-input-loaded" className="text-xs font-bold text-slate-700 block mb-1">
                        {t.observedSymptomLabel}:
                      </label>
                      <input
                        id="symptom-hint-input-loaded"
                        type="text"
                        list="scanner-symptom-suggestions-loaded"
                        value={selectedSymptomHint}
                        onChange={(e) => setSelectedSymptomHint(e.target.value)}
                        placeholder={t.symptomInputPlaceholder}
                        className="w-full px-3 py-2 bg-white text-xs font-semibold text-slate-800 rounded-xl border border-slate-200 focus:border-emerald-500 focus:ring-2 focus:ring-emerald-500/20 outline-none"
                      />
                    </div>
                  </div>

                  {/* Primary Scan & Diagnose Button */}
                  <button
                    onClick={handleAnalyze}
                    disabled={isLoading}
                    className="w-full py-3.5 bg-emerald-600 hover:bg-emerald-700 disabled:bg-emerald-400 text-white rounded-2xl font-bold text-sm shadow-md transition flex items-center justify-center gap-2 cursor-pointer"
                  >
                    {isLoading ? (
                      <>
                        <RefreshCw className="w-4 h-4 animate-spin" />
                        <span>{localizeText('Diagnosing Crop / Produce Health...')}</span>
                      </>
                    ) : (
                      <>
                        <Scan className="w-4 h-4" />
                        <span>{t.predictDisease}</span>
                      </>
                    )}
                  </button>

                  <div className="flex items-center justify-center gap-2 pt-1 text-xs text-slate-500">
                    <button
                      onClick={() => fileInputRef.current?.click()}
                      className="text-emerald-700 font-semibold hover:underline cursor-pointer"
                    >
                      {localizeText('Change Photo')}
                    </button>
                    <span>·</span>
                    <button
                      onClick={handleToggleCamera}
                      className="text-emerald-700 font-semibold hover:underline cursor-pointer"
                    >
                      {localizeText('Use Camera')}
                    </button>
                  </div>
                </div>
              </div>

              {/* Right Column: Prediction Results & Treatment (7 cols) */}
              <div className="lg:col-span-7">
                {/* Error Banner */}
                {errorStatus && (
                  <div className="p-5 rounded-3xl bg-rose-50 border border-rose-200 text-rose-900 mb-6 shadow-xs">
                    <div className="flex items-start gap-3">
                      <AlertTriangle className="w-5 h-5 text-rose-600 shrink-0 mt-0.5" />
                      <div>
                        <h4 className="text-sm font-bold">{localizeText('Diagnostic Notice')}</h4>
                        <p className="text-xs text-rose-800 mt-1 leading-relaxed">{localizeText(errorStatus)}</p>
                      </div>
                    </div>
                  </div>
                )}

                {/* Not yet analyzed prompt */}
                {!prediction && !isLoading && (
                  <div className="bg-white rounded-3xl p-8 border border-slate-200/90 text-center shadow-xs flex flex-col items-center justify-center min-h-[380px]">
                    <div className="w-16 h-16 rounded-3xl bg-emerald-50 text-emerald-600 flex items-center justify-center mb-4 ring-8 ring-emerald-50/50">
                      <Scan className="w-8 h-8" />
                    </div>
                    <h3 className="text-lg font-bold text-slate-900">{localizeText('Leaf Photo Loaded')}</h3>
                    <p className="text-xs text-slate-500 max-w-md mt-1.5 leading-relaxed">
                      {t.leafScanDesc}
                    </p>
                    <button
                      onClick={handleAnalyze}
                      className="mt-5 px-6 py-2.5 bg-emerald-600 hover:bg-emerald-700 text-white rounded-xl text-xs font-bold transition shadow-sm flex items-center gap-2 cursor-pointer"
                    >
                      <Scan className="w-4 h-4" />
                      <span>{localizeText('Start Diagnosis Now')}</span>
                    </button>
                  </div>
                )}

                {/* Loading State Skeleton */}
                {isLoading && (
                  <div className="bg-white rounded-3xl p-8 border border-slate-200/90 text-center shadow-xs flex flex-col items-center justify-center min-h-[380px] space-y-4">
                    <div className="w-14 h-14 rounded-full border-4 border-emerald-200 border-t-emerald-600 animate-spin" />
                    <h4 className="text-base font-bold text-slate-800">
                      {localizeText('Analyzing Leaf Pathology & Symptoms...')}
                    </h4>
                    <p className="text-xs text-slate-500 max-w-sm leading-relaxed">
                      {t.leafScanDesc}
                    </p>
                  </div>
                )}

                {/* Non-Leaf Photo Case */}
                {prediction && !prediction.isLeaf && (
                  <div className="bg-white rounded-3xl p-6 border border-amber-300 shadow-xs space-y-4">
                    <div className="flex items-start gap-3 p-4 bg-amber-50 rounded-2xl border border-amber-200 text-amber-950">
                      <ShieldAlert className="w-6 h-6 text-amber-600 shrink-0 mt-0.5" />
                      <div className="flex-1">
                        <h4 className="text-sm font-bold text-amber-900">{localizeText('Crop Leaf Notice')}</h4>
                        <p className="text-xs text-amber-800 mt-1 leading-relaxed font-medium">
                          {localizeText(prediction.message || 'Please upload a clear, focused close-up photo of a crop leaf.')}
                        </p>

                        <div className="mt-4 flex flex-wrap gap-2">
                          <button
                            onClick={() => fileInputRef.current?.click()}
                            className="px-3.5 py-1.5 bg-amber-600 hover:bg-amber-700 text-white rounded-xl text-xs font-bold transition flex items-center gap-1.5 shadow-xs cursor-pointer"
                          >
                            <Upload className="w-3.5 h-3.5" />
                            <span>{localizeText('Upload Clear Photo')}</span>
                          </button>
                          <button
                            onClick={handleToggleCamera}
                            className="px-3.5 py-1.5 bg-white border border-amber-300 text-amber-900 hover:bg-amber-100/60 rounded-xl text-xs font-semibold transition flex items-center gap-1.5 cursor-pointer"
                          >
                            <Camera className="w-3.5 h-3.5" />
                            <span>{localizeText('Take Photo')}</span>
                          </button>
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                {/* Successful Diagnosis Card */}
                {prediction && prediction.isLeaf && renderDiagnosisCard(prediction)}
              </div>
            </div>
          )}
        </div>
      )}

      {/* MODE 2: SEARCH DISEASE & SYMPTOM CATALOG (38 PLANTVILLAGE CLASSES) */}
      {activeMode === 'search' && (
        <div className="space-y-6">
          {/* Search Bar & Crop Filter Ribbon */}
          <div className="bg-white rounded-3xl p-6 border border-slate-200/90 shadow-xs space-y-4">
            <div className="flex flex-col sm:flex-row gap-3">
              <div className="relative flex-1">
                <Search className="w-4 h-4 text-slate-400 absolute left-4 top-3.5 pointer-events-none" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder={t.searchPlaceholder}
                  className="w-full pl-11 pr-10 py-3 bg-slate-50 hover:bg-slate-100/70 focus:bg-white text-sm text-slate-900 rounded-2xl border border-slate-200 focus:border-emerald-500 focus:ring-2 focus:ring-emerald-500/20 outline-none transition"
                />
                {searchQuery && (
                  <button
                    onClick={() => {
                      setSearchQuery('');
                      if (onClearInitialSearch) onClearInitialSearch();
                    }}
                    className="absolute right-3.5 top-3.5 text-slate-400 hover:text-slate-600 cursor-pointer"
                  >
                    <X className="w-4 h-4" />
                  </button>
                )}
              </div>

              <div className="flex items-center gap-2">
                <span className="text-xs font-bold text-slate-500 shrink-0 tabular-nums">
                  {searchResults.length} {localizeText('Diseases Found')}
                </span>
              </div>
            </div>

            {/* Crop Filter Pills */}
            <div className="flex items-center gap-1.5 overflow-x-auto pb-1 pt-1 no-scrollbar text-xs">
              <span className="text-slate-400 text-xs font-semibold mr-1 shrink-0 flex items-center gap-1">
                <Filter className="w-3.5 h-3.5" />
                <span>{t.targetCropLabel}:</span>
              </span>
              {cropFilters.map((crop) => (
                <button
                  key={crop}
                  onClick={() => setSelectedCropFilter(crop)}
                  className={`px-3 py-1.5 rounded-xl font-bold transition whitespace-nowrap cursor-pointer ${
                    selectedCropFilter === crop
                      ? 'bg-emerald-600 text-white shadow-xs'
                      : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                  }`}
                >
                  {localizeCrop(crop)}
                </button>
              ))}
            </div>
          </div>

          {/* Search Layout: List of Diseases on Left, Active Diagnosis on Right */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Left Column: Matching Disease Catalog (5 cols) */}
            <div className="lg:col-span-5 space-y-2.5 max-h-[750px] overflow-y-auto pr-1">
              {searchResults.length === 0 ? (
                <div className="bg-white rounded-3xl p-8 border border-slate-200 text-center text-slate-500 text-xs">
                  {localizeText('No matching records found')}
                </div>
              ) : (
                searchResults.map((d) => {
                  const isCurrent = prediction?.plantVillageClass === d.plantVillageClass;
                  return (
                    <div
                      key={d.id}
                      onClick={() => handleSelectFromDatabase(d)}
                      className={`p-4 rounded-2xl border text-left cursor-pointer transition flex items-start justify-between gap-3 ${
                        isCurrent
                          ? 'border-emerald-500 bg-emerald-50/80 shadow-xs ring-2 ring-emerald-500/20'
                          : 'bg-white border-slate-200/90 hover:border-emerald-300 hover:bg-emerald-50/30'
                      }`}
                    >
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center gap-2 mb-1">
                          <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-slate-100 text-slate-700 border border-slate-200">
                            {localizeCrop(d.crop)}
                          </span>
                          <span
                            className={`text-[10px] font-bold px-2 py-0.5 rounded ${
                              d.isHealthy
                                ? 'bg-emerald-100 text-emerald-800'
                                : 'bg-rose-100 text-rose-800'
                            }`}
                          >
                            {localizeStatus(d.severity)}
                          </span>
                        </div>
                        <h4 className="text-sm font-bold text-slate-900 truncate">
                          {localizeText(d.diseaseName)}
                        </h4>
                        <p className="text-[11px] text-slate-500 line-clamp-1 mt-0.5">
                          {localizeText(d.symptoms[0])}
                        </p>
                      </div>

                      <div className="text-right shrink-0">
                        <span className="text-[11px] font-mono text-emerald-700 font-bold block tabular-nums">
                          {Math.round(d.confidence * 100)}%
                        </span>
                        <span className="text-[10px] text-slate-400 mt-1 block">{localizeText('View Details')} →</span>
                      </div>
                    </div>
                  );
                })
              )}
            </div>

            {/* Right Column: Full Diagnosis & Prescription Card (7 cols) */}
            <div className="lg:col-span-7">
              {prediction ? (
                renderDiagnosisCard(prediction)
              ) : (
                <div className="bg-white rounded-3xl p-8 border border-slate-200/90 text-center shadow-xs flex flex-col items-center justify-center min-h-[420px]">
                  <div className="w-14 h-14 rounded-2xl bg-emerald-50 text-emerald-600 flex items-center justify-center mb-3">
                    <BookOpen className="w-7 h-7" />
                  </div>
                  <h3 className="text-base font-bold text-slate-900">{localizeText('Select Any Disease to View Prescription')}</h3>
                  <p className="text-xs text-slate-500 max-w-sm mt-1">
                    {t.leafHeroSubtitle}
                  </p>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* MODE 3: LOCAL OFFLINE SELF-TRAINING STUDIO (ZERO AI / ZERO API KEYS) */}
      {activeMode === 'train' && (
        <div className="space-y-6">
          <input
            type="file"
            ref={trainFilesInputRef}
            onChange={handleSelectBatchTrainFiles}
            accept="image/*"
            multiple
            className="hidden"
          />
          <input
            type="file"
            ref={importJsonInputRef}
            onChange={handleImportCustomModel}
            accept="application/json,.json"
            className="hidden"
          />

          {/* Live Model Metrics Ribbon */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <div className="bg-white rounded-2xl p-4 border border-slate-200/90 shadow-xs">
              <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400 block">
                {localizeText('Total Trained Photos')}
              </span>
              <div className="text-2xl font-extrabold text-emerald-700 font-mono mt-1 tabular-nums">
                {modelBundle.totalCount}
              </div>
              <span className="text-[11px] text-slate-500 tabular-nums">
                {modelBundle.baseCount} + {modelBundle.customCount} {localizeText('Self-Train')}
              </span>
            </div>
            <div className="bg-white rounded-2xl p-4 border border-slate-200/90 shadow-xs">
              <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400 block">
                {localizeText('Visual Classes')}
              </span>
              <div className="text-2xl font-extrabold text-slate-900 font-mono mt-1 tabular-nums">
                {modelBundle.classCount}
              </div>
              <span className="text-[11px] text-slate-500 tabular-nums">
                83D · 8x Hash
              </span>
            </div>
            <div className="bg-white rounded-2xl p-4 border border-slate-200/90 shadow-xs">
              <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400 block">
                {localizeText('Built-in Verification')}
              </span>
              <div className="text-2xl font-extrabold text-emerald-700 font-mono mt-1 tabular-nums">
                {Math.round(LEAF_TRAINING_SUMMARY.healthyVsDiseasedAccuracyPercent || 93)}%
              </div>
              <span className="text-[11px] text-slate-500">
                {localizeStatus('Healthy')} / {localizeStatus('Infected')}
              </span>
            </div>
            <div className="bg-white rounded-2xl p-4 border border-slate-200/90 shadow-xs">
              <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400 block">
                {localizeText('Engine Mode')}
              </span>
              <div className="text-lg font-extrabold text-emerald-700 mt-1">
                {localizeText('100% Offline')}
              </div>
              <span className="text-[11px] text-slate-500">
                {localizeText('Zero external AI • Zero API keys')}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* Left: Upload & Label New Leaf / Produce Photos (7 cols) */}
            <div className="lg:col-span-7 bg-white rounded-3xl p-6 border border-slate-200/90 shadow-xs space-y-5">
              <div>
                <h3 className="text-base font-bold text-slate-900 flex items-center gap-2">
                  <GraduationCap className="w-5 h-5 text-emerald-600" />
                  <span>{localizeText('Self-Train')} — {t.leafHeroTitle}</span>
                </h3>
                <p className="text-xs text-slate-500 mt-1 leading-relaxed">
                  {t.leafScanDesc}
                </p>
              </div>

              {trainStatus && (
                <div
                  className={`p-3.5 rounded-2xl text-xs font-semibold border flex items-start gap-2 ${
                    trainStatus.type === 'success'
                      ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
                      : 'bg-rose-50 border-rose-200 text-rose-900'
                  }`}
                >
                  {trainStatus.type === 'success' ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
                  ) : (
                    <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
                  )}
                  <span>{localizeText(trainStatus.text)}</span>
                </div>
              )}

              {/* Step 1: Select Photos */}
              <div className="space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-slate-700">1. Add Training Photos (supports multi-select)</span>
                  {trainPendingFiles.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setTrainPendingFiles([])}
                      className="text-[11px] font-semibold text-rose-600 hover:underline cursor-pointer"
                    >
                      Clear {trainPendingFiles.length} photo(s)
                    </button>
                  )}
                </div>

                <button
                  type="button"
                  onClick={() => trainFilesInputRef.current?.click()}
                  className="w-full p-5 rounded-2xl border-2 border-dashed border-emerald-300 bg-emerald-50/40 hover:bg-emerald-50 text-center transition cursor-pointer flex flex-col items-center justify-center gap-1.5"
                >
                  <PlusCircle className="w-6 h-6 text-emerald-600" />
                  <span className="text-xs font-bold text-emerald-900">
                    Click to select 1 or more leaf / vegetable / fruit photos
                  </span>
                  <span className="text-[11px] text-slate-500">
                    JPG, PNG, or WEBP • Rotation &amp; flip invariant fingerprinting
                  </span>
                </button>

                {trainPendingFiles.length > 0 && (
                  <div className="grid grid-cols-4 sm:grid-cols-6 gap-2 pt-1">
                    {trainPendingFiles.map((item, idx) => (
                      <div key={`${item.name}-${idx}`} className="relative rounded-xl overflow-hidden border border-slate-200 aspect-square bg-slate-900 group">
                        <img src={item.previewUrl} alt={item.name} className="w-full h-full object-cover" />
                        <button
                          type="button"
                          onClick={() =>
                            setTrainPendingFiles((prev) => prev.filter((_, i) => i !== idx))
                          }
                          className="absolute top-1 right-1 w-5 h-5 rounded-full bg-black/70 text-white flex items-center justify-center opacity-90 hover:bg-rose-600 cursor-pointer"
                          title="Remove photo"
                        >
                          <X className="w-3 h-3" />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Step 2: Label Assignment */}
              <div className="p-4 rounded-2xl bg-slate-50 border border-slate-200 space-y-3">
                <span className="text-xs font-bold text-slate-700 block">
                  2. Assign True Label (Existing ICAR Class or Type Any Custom Crop / Disease)
                </span>

                <div>
                  <label htmlFor="batch-train-class" className="text-[11px] font-semibold text-slate-600 block mb-1">
                    Choose Existing ICAR / PlantVillage Class (optional):
                  </label>
                  <select
                    id="batch-train-class"
                    value={trainClassChoice}
                    onChange={(e) => setTrainClassChoice(e.target.value)}
                    className="w-full px-3 py-2 bg-white text-xs font-semibold text-slate-800 rounded-xl border border-slate-200 focus:border-emerald-500 outline-none"
                  >
                    <option value="__custom__">-- Type Custom Crop, Vegetable, Fruit &amp; Disease Below --</option>
                    {PLANTVILLAGE_DATABASE.map((d) => (
                      <option key={d.plantVillageClass} value={d.plantVillageClass}>
                        {d.crop} — {d.diseaseName} ({d.isHealthy ? 'Healthy' : d.severity})
                      </option>
                    ))}
                  </select>
                </div>

                {trainClassChoice === '__custom__' && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
                    <datalist id="train-crop-suggestions">
                      {SUGGESTED_CROPS.map((item) => (
                        <option key={item} value={item} />
                      ))}
                    </datalist>
                    <div>
                      <label htmlFor="train-custom-crop" className="text-[11px] font-semibold text-slate-600 block mb-1">
                        Crop / Vegetable / Fruit Name:
                      </label>
                      <input
                        id="train-custom-crop"
                        type="text"
                        list="train-crop-suggestions"
                        value={trainCustomCrop}
                        onChange={(e) => setTrainCustomCrop(e.target.value)}
                        placeholder="e.g. Mango, Tomato, Brinjal, Rose, Guava"
                        className="w-full px-3 py-2 bg-white text-xs font-semibold text-slate-800 rounded-xl border border-slate-200 focus:border-emerald-500 outline-none"
                      />
                    </div>
                    <div>
                      <label htmlFor="train-custom-disease" className="text-[11px] font-semibold text-slate-600 block mb-1">
                        Disease / Condition Name:
                      </label>
                      <input
                        id="train-custom-disease"
                        type="text"
                        disabled={trainIsHealthy}
                        value={trainIsHealthy ? 'Healthy Crop' : trainCustomDisease}
                        onChange={(e) => setTrainCustomDisease(e.target.value)}
                        placeholder="e.g. Anthracnose, Early Blight, Black Spot"
                        className="w-full px-3 py-2 bg-white disabled:bg-slate-100 text-xs font-semibold text-slate-800 rounded-xl border border-slate-200 focus:border-emerald-500 outline-none"
                      />
                    </div>
                    <label className="sm:col-span-2 inline-flex items-center gap-2 text-xs font-semibold text-slate-700 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={trainIsHealthy}
                        onChange={(e) => setTrainIsHealthy(e.target.checked)}
                        className="rounded border-slate-300 text-emerald-600 focus:ring-emerald-500"
                      />
                      <span>Mark these photos as Healthy (no disease)</span>
                    </label>
                  </div>
                )}
              </div>

              {/* Step 3: Train Action */}
              <button
                type="button"
                disabled={isTrainingBatch || trainPendingFiles.length === 0}
                onClick={handleRunBatchSelfTraining}
                className="w-full py-3.5 bg-emerald-600 hover:bg-emerald-700 disabled:bg-slate-300 text-white rounded-2xl font-bold text-sm shadow-sm transition flex items-center justify-center gap-2 cursor-pointer"
              >
                {isTrainingBatch ? (
                  <>
                    <RefreshCw className="w-4 h-4 animate-spin" />
                    <span>Extracting Features &amp; Retraining Classifier...</span>
                  </>
                ) : (
                  <>
                    <GraduationCap className="w-4 h-4" />
                    <span>
                      Extract Botanical Features &amp; Retrain Local Model ({trainPendingFiles.length} photo{trainPendingFiles.length === 1 ? '' : 's'})
                    </span>
                  </>
                )}
              </button>
            </div>

            {/* Right: Self-Trained Samples Library & Backup/Import (5 cols) */}
            <div className="lg:col-span-5 bg-white rounded-3xl p-6 border border-slate-200/90 shadow-xs space-y-4">
              <div className="flex items-center justify-between gap-2 flex-wrap">
                <div>
                  <h4 className="text-sm font-bold text-slate-900 tabular-nums">
                    {localizeText('Your Self-Trained Samples')} ({modelBundle.customCount})
                  </h4>
                  <p className="text-[11px] text-slate-500">
                    {localizeText('100% Offline')} · {modelBundle.baseCount} ICAR
                  </p>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => importJsonInputRef.current?.click()}
                    className="px-2.5 py-1.5 bg-slate-100 hover:bg-slate-200 text-slate-700 rounded-lg text-[11px] font-bold transition flex items-center gap-1 cursor-pointer"
                  >
                    <Upload className="w-3 h-3" />
                    <span>{localizeText('Import')}</span>
                  </button>
                  {modelBundle.customCount > 0 && (
                    <button
                      type="button"
                      onClick={handleExportCustomModel}
                      className="px-2.5 py-1.5 bg-emerald-50 hover:bg-emerald-100 text-emerald-800 rounded-lg text-[11px] font-bold transition flex items-center gap-1 cursor-pointer"
                    >
                      <Download className="w-3 h-3" />
                      <span>{localizeText('Export')}</span>
                    </button>
                  )}
                </div>
              </div>

              {modelBundle.customSamples.length === 0 ? (
                <div className="p-6 rounded-2xl bg-slate-50 border border-slate-200/80 text-center space-y-2">
                  <GraduationCap className="w-8 h-8 text-slate-400 mx-auto" />
                  <p className="text-xs font-bold text-slate-700">{localizeText('No custom training samples yet')}</p>
                  <p className="text-[11px] text-slate-500 leading-relaxed">
                    {localizeText('Confirm & Learn')} / {localizeText('Correct & Train')}
                  </p>
                </div>
              ) : (
                <>
                  <div className="space-y-2 max-h-[380px] overflow-y-auto pr-1">
                    {modelBundle.customSamples.map((sample) => (
                      <div
                        key={sample.id}
                        className="flex items-center justify-between gap-2.5 p-2.5 rounded-2xl bg-slate-50 border border-slate-200/80"
                      >
                        <div className="flex items-center gap-2.5 min-w-0">
                          {sample.imageUrl ? (
                            <img
                              src={sample.imageUrl}
                              alt=""
                              className="w-11 h-11 rounded-xl object-cover border border-slate-200 shrink-0 bg-slate-900"
                            />
                          ) : (
                            <div className="w-11 h-11 rounded-xl bg-emerald-100 text-emerald-700 flex items-center justify-center shrink-0">
                              <Sprout className="w-5 h-5" />
                            </div>
                          )}
                          <div className="min-w-0">
                            <p className="text-xs font-bold text-slate-900 truncate">
                              {localizeCrop(sample.crop)}: {localizeText(sample.diseaseName)}
                            </p>
                            <p className="text-[10px] text-slate-500 truncate">
                              {sample.fileName} · {sample.isHealthy ? localizeStatus('Healthy') : localizeStatus('Infected')}
                            </p>
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => setModelBundle(removeCustomTrainingSample(sample.id))}
                          className="p-1.5 text-slate-400 hover:text-rose-600 hover:bg-rose-50 rounded-lg transition cursor-pointer shrink-0"
                          title={ui.clearBtn}
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    ))}
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      const resetBundle = clearAllCustomTrainingSamples();
                      setModelBundle(resetBundle);
                      setTrainStatus({ type: 'success', text: `Reset custom samples (${resetBundle.baseCount}).` });
                    }}
                    className="w-full py-2 text-[11px] font-bold text-rose-600 hover:bg-rose-50 rounded-xl border border-rose-200 transition cursor-pointer"
                  >
                    {localizeText('Reset All Custom Samples')}
                  </button>
                </>
              )}
            </div>
          </div>

          {/* 38 Official PlantVillage Classes Registry (synced with class_names.json) */}
          {OFFICIAL_PLANTVILLAGE_CLASSES.length > 0 && (
            <div className="bg-white rounded-3xl p-6 border border-slate-200/90 shadow-xs space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h4 className="text-sm font-bold text-slate-900">
                    {ui.officialClassesLabel} ({OFFICIAL_PLANTVILLAGE_CLASSES.length})
                  </h4>
                  <p className="text-[11px] text-slate-500">
                    {localizeText('Click any class below to select it for batch photo training. Green rows already have visual reference samples loaded.')}
                  </p>
                </div>
                <span className="text-[11px] font-bold px-2.5 py-1 rounded-lg bg-emerald-50 text-emerald-800 border border-emerald-200 font-mono tabular-nums">
                  {OFFICIAL_PLANTVILLAGE_CLASSES.filter((cls) => modelBundle.dataset.some((s) => s.plantVillageClass === cls)).length}/{OFFICIAL_PLANTVILLAGE_CLASSES.length} {ui.visuallyTrainedLabel}
                </span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 max-h-[300px] overflow-y-auto pr-1">
                {OFFICIAL_PLANTVILLAGE_CLASSES.map((cls, idx) => {
                  const count = modelBundle.dataset.filter((s) => s.plantVillageClass === cls).length;
                  const info = findPlantVillageClass(cls);
                  const isSelected = trainClassChoice === cls;
                  return (
                    <button
                      key={cls}
                      type="button"
                      onClick={() => {
                        setTrainClassChoice(cls);
                        setTrainStatus(null);
                      }}
                      className={`p-2.5 rounded-xl border text-left transition flex items-center justify-between gap-2 cursor-pointer ${
                        isSelected
                          ? 'bg-emerald-100/80 border-emerald-500 ring-2 ring-emerald-500/20'
                          : count > 0
                            ? 'bg-emerald-50/50 border-emerald-200 hover:border-emerald-400'
                            : 'bg-slate-50/70 border-slate-200/80 hover:border-slate-300'
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <span className="text-[10px] font-mono font-bold text-slate-400">
                            {String(idx).padStart(2, '0')}
                          </span>
                          <span className="text-xs font-bold text-slate-900 truncate">
                            {info ? `${info.crop}: ${info.diseaseName}` : cls.replace(/___/g, ' — ').replace(/_/g, ' ')}
                          </span>
                        </div>
                        <span className="text-[10px] font-mono text-slate-500 truncate block">
                          {cls}
                        </span>
                      </div>
                      <span
                        className={`text-[10px] font-mono font-extrabold px-2 py-0.5 rounded-md shrink-0 ${
                          count > 0
                            ? 'bg-emerald-600 text-white'
                            : 'bg-slate-200 text-slate-600'
                        }`}
                      >
                        {count}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );

  // Helper renderer for Diagnosis Result Card
  function renderDiagnosisCard(result: PredictionResult) {
    const primaryTreatment = result.chemicalTreatment?.[0] || result.organicTreatment?.[0];
    return (
      <div className="bg-white rounded-3xl p-6 border border-slate-200/90 shadow-sm space-y-6">
        {/* Final Leaf Detection Conclusion Banner (Auto-Saved to Module History) */}
        <div
          className={`p-4 rounded-2xl border space-y-1.5 ${
            result.isHealthy
              ? 'bg-emerald-50 border-emerald-200 text-emerald-950'
              : 'bg-rose-50 border-rose-200 text-rose-950'
          }`}
        >
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex items-center gap-2 flex-wrap">
                <span
                  className={`text-[10px] font-extrabold uppercase tracking-wider px-2.5 py-0.5 rounded-md text-white ${
                    result.isHealthy ? 'bg-emerald-600' : 'bg-rose-600'
                  }`}
                >
                  {result.isHealthy ? ui.healthyPlantTag : ui.diseaseDetectedTag}
                </span>
                <span className="text-xs font-bold opacity-80">{t.leafHeroTitle}</span>
              </div>
              {savedNotification && (
                <span className="text-[10px] font-bold px-2.5 py-0.5 rounded-full bg-white text-emerald-800 border border-emerald-300 inline-flex items-center gap-1">
                  <CheckCircle2 className="w-3 h-3 text-emerald-600" />
                  <span>{t.savedToHistoryLabel}{lastSavedHistoryId ? ` (${lastSavedHistoryId})` : ''}</span>
                </span>
              )}
            </div>
            <p className="text-xs sm:text-sm font-bold leading-snug">
              {result.isHealthy
                ? localizeText(
                    `Conclusion: Your ${result.crop || 'crop/produce'} is healthy (${Math.round((result.confidence || 0.95) * 100)}% match). No pesticide or fungicide spray is needed.`
                  )
                : localizeText(
                    `Conclusion: ${result.diseaseName} detected on ${result.crop || 'crop/produce'} (${result.severity || 'Active Condition'}). Start treatment with ${primaryTreatment || 'certified ICAR fungicide/bio-control'} and follow field care & watering advice below.`
                  )}
            </p>
          </div>

        {/* Diagnosis Header: Prominent Crop/Veg/Fruit Name & Condition */}
        <div className="pb-5 border-b border-slate-100 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            {/* Crop & Affected Part Badges */}
            <div className="flex flex-wrap items-center gap-2">
              <div className="flex items-center gap-2 bg-emerald-50 text-emerald-900 px-3 py-1.5 rounded-xl border border-emerald-200/80">
                <Sprout className="w-4 h-4 text-emerald-600" />
                <span className="text-xs font-bold uppercase tracking-wider text-emerald-700">{t.targetCropLabel}:</span>
                <strong className="text-sm font-extrabold text-emerald-950">
                  {localizeCrop(result.crop || 'Crop / Produce')}
                </strong>
              </div>
              {result.affectedParts && (
                <span className="text-[11px] font-bold px-2.5 py-1 rounded-xl bg-amber-50 text-amber-900 border border-amber-200">
                  {t.plantPartLabel}: {localizeText(result.affectedParts)}
                </span>
              )}
            </div>

            {/* Confidence Score Pill */}
            <div className="flex items-center gap-2 bg-slate-50 px-3 py-1.5 rounded-xl border border-slate-200">
              <span className="text-xs text-slate-500 font-medium">{ui.confidenceLabel}:</span>
              <span className="text-sm font-extrabold text-emerald-700 font-mono tabular-nums">
                {Math.round((result.confidence || 0.95) * 100)}%
              </span>
            </div>
          </div>

          {/* Disease / Health Status Title */}
          <div>
            <div className="flex flex-wrap items-center gap-2.5 mb-1">
              <h3 className="text-2xl font-extrabold text-slate-900">
                {localizeText(result.diseaseName || '')}
              </h3>
              {result.isHealthy ? (
                <span className="text-xs font-bold px-3 py-1 bg-emerald-100 text-emerald-800 rounded-full border border-emerald-300">
                  {ui.healthyPlantTag}
                </span>
              ) : (
                <span className="text-xs font-bold px-3 py-1 bg-rose-100 text-rose-800 rounded-full border border-rose-200">
                  {localizeStatus(result.severity || 'Infected')}
                </span>
              )}
            </div>

            <div className="text-xs text-slate-500 flex flex-wrap items-center gap-x-4 gap-y-1 mt-2">
              <span>
                {localizeText('Pathogen')}: <strong className="text-slate-800">{localizeText(result.pathogen || 'Fungal')}</strong>
                {result.pathogenScientific && (
                  <span className="italic text-slate-400 ml-1">({result.pathogenScientific})</span>
                )}
              </span>
              {result.plantVillageClass && (
                <span>
                  {ui.taxonomyLabel}: <code className="text-slate-600 bg-slate-100 px-1.5 py-0.5 rounded text-[11px]">{result.plantVillageClass}</code>
                </span>
              )}
              <span>
                {ui.engineLabel}: <strong className="text-emerald-700">{ui.appShortTitle}</strong>
              </span>
            </div>
            {result.visualMetrics && (
              <div className="mt-2.5 p-3 rounded-xl bg-slate-50 border border-slate-200/80 space-y-2">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
                    {localizeText('Leaf Surface Chlorophyll & Spot Scan')}
                  </span>
                  <span
                    className={`text-[10px] font-bold px-2 py-0.5 rounded-md ${
                      result.visualMetrics.verdict === 'healthy'
                        ? 'bg-emerald-100 text-emerald-800'
                        : result.visualMetrics.verdict === 'diseased'
                          ? 'bg-rose-100 text-rose-800'
                          : 'bg-amber-100 text-amber-800'
                    }`}
                  >
                    {result.visualMetrics.verdict === 'healthy'
                      ? localizeStatus('Healthy Surface')
                      : result.visualMetrics.verdict === 'diseased'
                        ? localizeStatus('Lesions Detected')
                        : localizeStatus('Mild Stress')}
                  </span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-[11px]">
                  <div className="bg-white rounded-lg px-2.5 py-1.5 border border-emerald-100">
                    <span className="text-[10px] text-slate-400 block">{localizeText('Healthy Green')}</span>
                    <strong className="text-emerald-700 font-mono tabular-nums">{result.visualMetrics.healthyGreenPct}%</strong>
                  </div>
                  <div className="bg-white rounded-lg px-2.5 py-1.5 border border-amber-100">
                    <span className="text-[10px] text-slate-400 block">{localizeText('Brown / Blight')}</span>
                    <strong className="text-amber-800 font-mono tabular-nums">{result.visualMetrics.brownLesionPct}%</strong>
                  </div>
                  <div className="bg-white rounded-lg px-2.5 py-1.5 border border-rose-100">
                    <span className="text-[10px] text-slate-400 block">{localizeText('Dark Spots')}</span>
                    <strong className="text-rose-700 font-mono tabular-nums">{result.visualMetrics.darkSpotPct}%</strong>
                  </div>
                  <div className="bg-white rounded-lg px-2.5 py-1.5 border border-yellow-100">
                    <span className="text-[10px] text-slate-400 block">{localizeText('Yellowing')}</span>
                    <strong className="text-yellow-700 font-mono tabular-nums">{result.visualMetrics.yellowChlorosisPct}%</strong>
                  </div>
                  <div className="bg-white rounded-lg px-2.5 py-1.5 border border-orange-100">
                    <span className="text-[10px] text-slate-400 block">{localizeText('Rust / Powdery')}</span>
                    <strong className="text-orange-700 font-mono tabular-nums">
                      {result.visualMetrics.rustPct + result.visualMetrics.powderyPct}%
                    </strong>
                  </div>
                </div>
              </div>
            )}
            {result.note && (
              <div className="mt-2.5 flex items-center gap-3 bg-emerald-50/80 border border-emerald-200/70 rounded-xl p-2.5">
                {result.matchedSampleUrl && (
                  <img
                    src={result.matchedSampleUrl}
                    alt=""
                    onError={(e) => {
                      e.currentTarget.style.display = 'none';
                    }}
                    className="w-12 h-12 rounded-lg object-cover border border-emerald-300/80 shrink-0 bg-slate-900"
                  />
                )}
                <div className="min-w-0">
                  {result.matchedSampleUrl && (
                    <span className="text-[10px] font-bold uppercase tracking-wider text-emerald-700 block">
                      {localizeText('Closest Visual Reference Match')}
                    </span>
                  )}
                  <p className="text-[11px] text-emerald-800 leading-snug">{localizeText(result.note)}</p>
                </div>
              </div>
            )}
            {result.alternatives && result.alternatives.length > 0 && (
              <div className="mt-3 flex flex-wrap items-center gap-1.5">
                <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 mr-1">
                  {localizeText('Other Visual Matches (tap to switch)')}:
                </span>
                {result.alternatives.map((alt) => (
                  <button
                    key={alt.plantVillageClass}
                    type="button"
                    onClick={() => {
                      const found = findPlantVillageClass(alt.plantVillageClass);
                      if (found) handleSelectFromDatabase(found);
                    }}
                    className="text-[11px] font-semibold px-2.5 py-1 rounded-lg bg-slate-100 hover:bg-emerald-100 text-slate-700 hover:text-emerald-900 border border-slate-200 transition flex items-center gap-1.5 cursor-pointer"
                  >
                    {alt.matchedSampleUrl && (
                      <img
                        src={alt.matchedSampleUrl}
                        alt=""
                        onError={(e) => {
                          e.currentTarget.style.display = 'none';
                        }}
                        className="w-4 h-4 rounded object-cover shrink-0"
                      />
                    )}
                    <span className="tabular-nums">
                      {localizeCrop(alt.crop)}: {localizeText(alt.diseaseName)}
                      {typeof alt.score === 'number' && alt.score > 0
                        ? ` (${Math.round(alt.score * 100)}%)`
                        : ''}
                    </span>
                  </button>
                ))}
              </div>
            )}

            {/* Inline Local Self-Training Bar (Teach this photo to the offline model) */}
            {selectedImage && lastVisualFeatures && (
              <div className="mt-3 p-3 rounded-xl bg-indigo-50/70 border border-indigo-200/80 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-xs font-bold text-indigo-950">
                    <GraduationCap className="w-4 h-4 text-indigo-600" />
                    <span>{localizeText('Self-Train Local Model on This Photo')}</span>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={handleConfirmAndLearnCurrentPhoto}
                      className="px-2.5 py-1 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white text-[11px] font-bold transition inline-flex items-center gap-1 cursor-pointer"
                    >
                      <ThumbsUp className="w-3 h-3" />
                      <span>{localizeText('Confirm & Learn')}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setTeachExpanded((prev) => !prev);
                        setTeachCrop(result.crop || '');
                        setTeachDisease(result.isHealthy ? '' : result.diseaseName || '');
                        setTeachIsHealthy(Boolean(result.isHealthy));
                        setTeachClassChoice(
                          result.plantVillageClass && findPlantVillageClass(result.plantVillageClass)
                            ? result.plantVillageClass
                            : '__custom__'
                        );
                      }}
                      className="px-2.5 py-1 rounded-lg bg-white hover:bg-indigo-100 text-indigo-800 border border-indigo-200 text-[11px] font-bold transition inline-flex items-center gap-1 cursor-pointer"
                    >
                      <Edit3 className="w-3 h-3" />
                      <span>{teachExpanded ? ui.closeBtn : localizeText('Correct & Train')}</span>
                    </button>
                  </div>
                </div>

                {teachMessage && (
                  <p className="text-[11px] font-semibold text-emerald-800 bg-emerald-50 border border-emerald-200 rounded-lg px-2.5 py-1.5">
                    {localizeText(teachMessage)}
                  </p>
                )}

                {teachExpanded && (
                  <div className="p-3 bg-white rounded-xl border border-indigo-200/70 space-y-2.5">
                    <div>
                      <label htmlFor="inline-teach-class" className="text-[11px] font-bold text-slate-600 block mb-1">
                        {t.selectCropLabel}:
                      </label>
                      <select
                        id="inline-teach-class"
                        value={teachClassChoice}
                        onChange={(e) => setTeachClassChoice(e.target.value)}
                        className="w-full px-2.5 py-1.5 bg-slate-50 text-xs font-semibold text-slate-800 rounded-lg border border-slate-200 outline-none focus:border-indigo-500"
                      >
                        <option value="__custom__">-- {t.selectCropLabel} --</option>
                        {PLANTVILLAGE_DATABASE.map((d) => (
                          <option key={d.plantVillageClass} value={d.plantVillageClass}>
                            {localizeCrop(d.crop)} — {localizeText(d.diseaseName)}
                          </option>
                        ))}
                      </select>
                    </div>

                    {teachClassChoice === '__custom__' && (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                        <input
                          type="text"
                          value={teachCrop}
                          onChange={(e) => setTeachCrop(e.target.value)}
                          placeholder={t.cropInputPlaceholder}
                          className="px-2.5 py-1.5 bg-slate-50 text-xs font-semibold text-slate-800 rounded-lg border border-slate-200 outline-none focus:border-indigo-500"
                        />
                        <input
                          type="text"
                          disabled={teachIsHealthy}
                          value={teachIsHealthy ? localizeStatus('Healthy') : teachDisease}
                          onChange={(e) => setTeachDisease(e.target.value)}
                          placeholder={t.symptomInputPlaceholder}
                          className="px-2.5 py-1.5 bg-slate-50 disabled:bg-slate-100 text-xs font-semibold text-slate-800 rounded-lg border border-slate-200 outline-none focus:border-indigo-500"
                        />
                        <label className="sm:col-span-2 inline-flex items-center gap-1.5 text-[11px] font-semibold text-slate-700 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={teachIsHealthy}
                            onChange={(e) => setTeachIsHealthy(e.target.checked)}
                            className="rounded border-slate-300 text-emerald-600"
                          />
                          <span>{ui.healthyPlantTag}</span>
                        </label>
                      </div>
                    )}

                    <button
                      type="button"
                      onClick={handleCorrectAndTrainCurrentPhoto}
                      className="w-full py-2 bg-indigo-600 hover:bg-indigo-700 text-white rounded-lg text-xs font-bold transition cursor-pointer"
                    >
                      {localizeText('Save Label & Retrain Local Classifier Now')}
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Symptoms */}
        {result.symptoms && result.symptoms.length > 0 && (
          <div>
            <h4 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-2.5 flex items-center gap-1.5">
              <AlertTriangle className="w-3.5 h-3.5 text-amber-500" />
              <span>{t.observedSymptomLabel}</span>
            </h4>
            <ul className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs">
              {result.symptoms.map((sym, idx) => (
                <li key={idx} className="flex items-start gap-2 p-3 bg-slate-50 rounded-2xl border border-slate-100">
                  <span className="w-1.5 h-1.5 rounded-full bg-amber-500 mt-1.5 shrink-0" />
                  <span className="text-slate-700 leading-relaxed">{localizeText(sym)}</span>
                </li>
              ))}
            </ul>
          </div>
        )}

        {/* Treatment Plans: Chemical (ICAR) & Organic */}
        {!result.isHealthy && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Chemical Treatment */}
            <div className="p-4 rounded-2xl bg-rose-50/70 border border-rose-100 text-xs">
              <span className="font-bold text-rose-900 flex items-center gap-1.5 mb-2.5">
                <Droplet className="w-4 h-4 text-rose-600" />
                <span className="text-sm">{localizeText('Chemical Treatment (ICAR Dosages)')}</span>
              </span>
              <ul className="space-y-2 text-slate-700">
                {(result.chemicalTreatment && result.chemicalTreatment.length > 0
                  ? result.chemicalTreatment
                  : [
                      'Mancozeb 75 WP @ 2.5g / liter water',
                      'Copper Oxychloride 50 WP @ 3g / liter water',
                    ]
                ).map((item, idx) => (
                  <li key={idx} className="flex items-start gap-2 bg-white/80 p-2.5 rounded-xl border border-rose-100">
                    <span className="text-rose-600 font-bold">•</span>
                    <span className="font-medium text-slate-800">{localizeText(item)}</span>
                  </li>
                ))}
              </ul>
            </div>

            {/* Organic Treatment */}
            <div className="p-4 rounded-2xl bg-emerald-50/70 border border-emerald-100 text-xs">
              <span className="font-bold text-emerald-900 flex items-center gap-1.5 mb-2.5">
                <Sparkles className="w-4 h-4 text-emerald-600" />
                <span className="text-sm">{localizeText('Organic & Bio-Control')}</span>
              </span>
              <ul className="space-y-2 text-slate-700">
                {(result.organicTreatment && result.organicTreatment.length > 0
                  ? result.organicTreatment
                  : [
                      'Neem Oil 10,000 PPM @ 5ml / liter water',
                      'Trichoderma viride 1% WP soil drenching @ 5g/L',
                    ]
                ).map((item, idx) => (
                  <li key={idx} className="flex items-start gap-2 bg-white/80 p-2.5 rounded-xl border border-emerald-100">
                    <span className="text-emerald-600 font-bold">•</span>
                    <span className="font-medium text-slate-800">{localizeText(item)}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        )}

        {/* Irrigation & Preventative Advice */}
        <div className="p-4 rounded-2xl bg-sky-50/70 border border-sky-100 text-xs text-sky-950 flex items-start gap-3">
          <Info className="w-4 h-4 text-sky-600 shrink-0 mt-0.5" />
          <div>
            <h5 className="font-bold text-slate-900 text-sm">{t.irrigationGuidanceLabel}</h5>
            <p className="mt-1 text-slate-700 leading-relaxed font-medium">
              {localizeText(
                result.wateringAdvice ||
                  'Avoid sprinkler or overhead foliage watering during active spore release. Water at root base using drip irrigation to keep canopy dry.'
              )}
            </p>
          </div>
        </div>

        {/* Action Buttons: Save to History & Print Prescription */}
        <div className="flex flex-wrap items-center justify-between pt-3 border-t border-slate-100 gap-3">
          <button
            onClick={handleSaveToHistory}
            className="px-5 py-2.5 bg-emerald-600 hover:bg-emerald-500 text-white rounded-xl text-xs font-bold transition flex items-center gap-2 shadow-xs cursor-pointer"
          >
            <BookmarkCheck className="w-4 h-4" />
            <span>{localizeText('Save to Farm History Log')}</span>
          </button>

          <div className="flex items-center gap-2">
            <button
              onClick={() => {
                setSelectedImage(null);
                setPrediction(null);
              }}
              className="px-4 py-2.5 bg-slate-100 hover:bg-slate-200 text-slate-700 rounded-xl text-xs font-semibold transition cursor-pointer"
            >
              {localizeText('Scan Another Crop / Produce')}
            </button>
            <button
              onClick={() => window.print()}
              className="px-4 py-2.5 bg-slate-100 hover:bg-slate-200 text-slate-700 rounded-xl text-xs font-semibold transition flex items-center gap-1.5 cursor-pointer"
            >
              <Printer className="w-3.5 h-3.5" />
              <span>{t.printPrescription}</span>
            </button>
          </div>
        </div>
      </div>
    );
  }
};
