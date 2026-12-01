import React, { useState, useRef, useEffect } from 'react';
import { 
  Search, 
  Menu, 
  ChevronDown, 
  Globe, 
  Check, 
  Cpu, 
  ExternalLink
} from 'lucide-react';
import { useLanguage } from '../i18n/LanguageContext';

import { searchPlantVillage, DiseaseInfo } from '../data/plantVillageData';

interface HeaderProps {
  onOpenSidebar: () => void;
  onOpenTinkercad: () => void;
  onNavigateToTab: (tab: any) => void;
  onSearchSelectDisease?: (diseaseClassOrName: string) => void;
}

export const Header: React.FC<HeaderProps> = ({
  onOpenSidebar,
  onNavigateToTab,
  onSearchSelectDisease,
}) => {
  const {
    currentLang,
    languageMeta,
    setLanguage,
    availableLanguages,
    t,
    ui,
    localizeCrop,
    localizeStatus,
    localizeText,
  } = useLanguage();

  const [langDropdownOpen, setLangDropdownOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [diseaseResults, setDiseaseResults] = useState<DiseaseInfo[]>([]);
  const [otherResults, setOtherResults] = useState<Array<{ label: string; tab: string }>>([]);

  const langRef = useRef<HTMLDivElement>(null);

  // Close dropdowns on outside click
  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (langRef.current && !langRef.current.contains(event.target as Node)) {
        setLangDropdownOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const handleSearch = (e: React.ChangeEvent<HTMLInputElement>) => {
    const q = e.target.value;
    setSearchQuery(q);
    if (!q.trim()) {
      setDiseaseResults([]);
      setOtherResults([]);
      return;
    }

    const matchedDiseases = searchPlantVillage(q).slice(0, 5);
    setDiseaseResults(matchedDiseases);

    const generalTools: Array<{ label: string; keywords: string; tab: string }> = [
      {
        label: t.leafDiseaseDetection,
        keywords: 'leaf crop fruit vegetable disease scan plantvillage',
        tab: 'leaf-disease',
      },
      {
        label: t.soilReportAnalysis,
        keywords: 'soil npk ph report health card organic carbon',
        tab: 'soil-analysis',
      },
      {
        label: t.smartFarmMonitoring,
        keywords: 'smart farm monitoring moisture sensor arduino tinkercad iot',
        tab: 'smart-monitoring',
      },
      {
        label: t.fertilizerAndDosage,
        keywords: 'fertilizer urea dap mop dosage calculator ratio',
        tab: 'fertilizer',
      },
      {
        label: t.cropAdvisory,
        keywords: 'crop advisory rabi kharif season calendar spray',
        tab: 'crop-advisory',
      },
    ];

    const lower = q.toLowerCase();
    setOtherResults(
      generalTools
        .filter((item) => item.label.toLowerCase().includes(lower) || item.keywords.includes(lower))
        .slice(0, 4)
        .map(({ label, tab }) => ({ label, tab }))
    );
  };

  return (
    <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-md border-b border-slate-200/80 px-4 sm:px-6 py-3 transition-colors print:hidden">
      <div className="flex items-center justify-between gap-3">
        {/* Left: Mobile hamburger & Search bar */}
        <div className="flex items-center gap-3 flex-1 max-w-2xl">
          <button
            onClick={onOpenSidebar}
            className="lg:hidden p-2 rounded-xl text-slate-600 hover:text-slate-900 hover:bg-slate-100 transition cursor-pointer"
            aria-label="Open menu"
          >
            <Menu className="w-5 h-5" />
          </button>

          {/* Search Bar */}
          <div className="relative flex-1">
            <div className="absolute inset-y-0 start-0 ps-3.5 flex items-center pointer-events-none text-slate-400">
              <Search className="w-4 h-4" />
            </div>
            <input
              type="text"
              value={searchQuery}
              onChange={handleSearch}
              placeholder={t.searchPlaceholder}
              className="w-full ps-10 pe-4 py-2 bg-slate-50 hover:bg-slate-100/70 focus:bg-white text-sm text-slate-800 placeholder-slate-400 rounded-xl border border-slate-200/90 focus:border-emerald-500 focus:ring-2 focus:ring-emerald-500/20 outline-none transition"
            />

            {/* Quick Search Autocomplete */}
            {(diseaseResults.length > 0 || otherResults.length > 0) && (
              <div className="absolute top-full left-0 right-0 mt-1.5 bg-white rounded-2xl shadow-xl border border-slate-200 p-2 z-50 divide-y divide-slate-100 max-h-96 overflow-y-auto">
                {diseaseResults.length > 0 && (
                  <div className="p-1">
                    <div className="text-[10px] font-bold text-emerald-700 uppercase tracking-wider px-2 py-1 flex items-center justify-between">
                      <span>{ui.searchDiseasesHeading}</span>
                      <span className="text-[9px] font-mono bg-emerald-100 text-emerald-800 px-1.5 py-0.5 rounded">
                        PlantVillage
                      </span>
                    </div>
                    {diseaseResults.map((disease) => (
                      <button
                        key={disease.id}
                        onClick={() => {
                          if (onSearchSelectDisease) {
                            onSearchSelectDisease(disease.plantVillageClass);
                          }
                          onNavigateToTab('leaf-disease');
                          setSearchQuery('');
                          setDiseaseResults([]);
                          setOtherResults([]);
                        }}
                        className="w-full text-left px-3 py-2 text-xs rounded-xl hover:bg-emerald-50 text-slate-800 hover:text-emerald-900 transition flex items-center justify-between gap-2 cursor-pointer"
                      >
                        <div className="flex-1 min-w-0">
                          <div className="font-bold text-slate-900 flex items-center gap-1.5 flex-wrap">
                            <span>
                              {localizeCrop(disease.crop)}: {localizeText(disease.diseaseName)}
                            </span>
                            <span
                              className={`text-[9px] px-1.5 py-0.5 rounded font-semibold ${
                                disease.isHealthy
                                  ? 'bg-emerald-100 text-emerald-800'
                                  : 'bg-rose-100 text-rose-800'
                              }`}
                            >
                              {localizeStatus(disease.severity)}
                            </span>
                          </div>
                          <span className="text-[10px] text-slate-500 block truncate">
                            {localizeText(disease.symptoms[0] || '')}
                          </span>
                        </div>
                        <span className="text-[11px] font-semibold text-emerald-600 shrink-0">
                          {ui.diagnoseAction}
                        </span>
                      </button>
                    ))}
                  </div>
                )}

                {otherResults.length > 0 && (
                  <div className="p-1 pt-1.5">
                    <div className="text-[10px] font-bold text-slate-400 uppercase tracking-wider px-2 py-1">
                      {ui.searchToolsHeading}
                    </div>
                    {otherResults.map((res) => (
                      <button
                        key={res.tab}
                        onClick={() => {
                          onNavigateToTab(res.tab);
                          setSearchQuery('');
                          setDiseaseResults([]);
                          setOtherResults([]);
                        }}
                        className="w-full text-left px-3 py-1.5 text-xs text-slate-700 hover:bg-slate-100 rounded-xl transition flex items-center justify-between cursor-pointer"
                      >
                        <span>{res.label}</span>
                        <span className="text-[11px] text-slate-500 font-medium">{ui.openAction}</span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Right Action: Language Selector */}
        <div className="flex items-center gap-2 sm:gap-3">
          <div className="relative" ref={langRef}>
            <button
              onClick={() => setLangDropdownOpen(!langDropdownOpen)}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-slate-700 hover:text-slate-900 bg-slate-100/80 hover:bg-slate-200/70 border border-slate-200 text-xs font-medium transition cursor-pointer"
              title={ui.verifiedLanguagesTitle}
            >
              <Globe className="w-3.5 h-3.5 text-emerald-600" />
              <span className="max-w-[90px] sm:max-w-none truncate font-semibold">
                {languageMeta.nativeName}
              </span>
              <ChevronDown className="w-3 h-3 text-slate-400" />
            </button>

            {langDropdownOpen && (
              <div className="absolute end-0 mt-2 w-72 max-h-96 overflow-y-auto bg-white rounded-2xl shadow-xl border border-slate-200 p-2 z-50 divide-y divide-slate-100">
                <div className="p-2 pb-2">
                  <div className="text-xs font-bold text-slate-900 flex items-center justify-between gap-2">
                    <span>{ui.verifiedLanguagesTitle}</span>
                    <span className="text-[10px] font-bold text-emerald-700 bg-emerald-100 px-1.5 py-0.5 rounded shrink-0">
                      {ui.allVerifiedBadge}
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-500 mt-0.5">
                    {ui.verifiedLanguagesSubtitle}
                  </p>
                </div>

                <div className="pt-1.5 space-y-1">
                  {availableLanguages.map((lang) => {
                    const isSelected = currentLang === lang.code;
                    return (
                      <button
                        key={lang.code}
                        onClick={() => {
                          setLanguage(lang.code);
                          setLangDropdownOpen(false);
                        }}
                        className={`w-full text-left px-3 py-2 rounded-xl text-xs flex items-center justify-between transition cursor-pointer ${
                          isSelected
                            ? 'bg-emerald-600 text-white font-semibold'
                            : 'hover:bg-slate-100 text-slate-800'
                        }`}
                      >
                        <div className="flex flex-col pe-2 min-w-0">
                          <span className="font-semibold text-sm leading-tight truncate">
                            {lang.nativeName}{' '}
                            <span className="text-xs font-normal opacity-90">({lang.name})</span>
                          </span>
                          <span
                            className={`text-[10px] truncate ${
                              isSelected ? 'text-emerald-100' : 'text-slate-500'
                            }`}
                          >
                            {lang.state}
                          </span>
                        </div>

                        <div className="flex items-center gap-1.5 shrink-0">
                          <span
                            className={`text-[9px] px-1.5 py-0.5 rounded font-mono font-medium ${
                              isSelected
                                ? 'bg-emerald-700 text-white'
                                : 'bg-emerald-50 text-emerald-700 border border-emerald-200/60'
                            }`}
                          >
                            {ui.verifiedBadge}
                          </span>
                          {isSelected && <Check className="w-3.5 h-3.5 text-white" />}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </header>
  );
};
