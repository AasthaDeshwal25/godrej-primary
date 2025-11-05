import React, { useState, useEffect } from 'react';
import axios from 'axios';

const VendorMatching = () => {
  const [psOptions, setPsOptions] = useState([]);
  const [selectedPsId, setSelectedPsId] = useState('');
  const [topK, setTopK] = useState(20);
  const [batchSize, setBatchSize] = useState(5);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [loadingPs, setLoadingPs] = useState(true);
  const [expandedVendor, setExpandedVendor] = useState(null);
  const [selectedVendors, setSelectedVendors] = useState([]);

  useEffect(() => {
    const fetchPsOptions = async () => {
      try {
        const res = await axios.get('/api/problem_statements');
        setPsOptions(res.data);
        setLoadingPs(false);
      } catch (err) {
        setError('Failed to load problem statements');
        setLoadingPs(false);
      }
    };
    fetchPsOptions();
  }, []);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError('');
    setResults(null);
    setExpandedVendor(null);
    setSelectedVendors([]);

    try {
      const res = await axios.post('/api/vendor_matching', {
        ps_id: selectedPsId,
        top_k: topK,
        batch_size: batchSize,
      });
      setResults(res.data);
    } catch (err) {
      setError(err.response?.data?.error || 'Error matching vendors');
    } finally {
      setLoading(false);
    }
  };

  const handleDownload = async () => {
    try {
      window.location.href = `/api/download_results/${selectedPsId}`;
    } catch {
      setError('Error downloading results');
    }
  };

  const toggleSelect = (index) => {
    setSelectedVendors((prev) =>
      prev.includes(index)
        ? prev.filter((i) => i !== index)
        : [...prev, index]
    );
  };

  const getScoreColor = (score) => {
    if (score >= 80) return 'text-green-400';
    if (score >= 60) return 'text-yellow-400';
    if (score >= 40) return 'text-orange-400';
    return 'text-red-400';
  };

  const getProgressColor = (score) => {
    if (score >= 80) return 'bg-green-500';
    if (score >= 60) return 'bg-yellow-500';
    if (score >= 40) return 'bg-orange-500';
    return 'bg-red-500';
  };

  if (loadingPs) return <p className="text-center text-white">Loading problem statements...</p>;
  if (error && !psOptions.length) return <p className="text-center text-red-400">{error}</p>;

  return (
    <div className="max-w-6xl mx-auto py-16 space-y-8">
      <h1 className="text-3xl font-bold text-white text-center mb-6">
        🔍 Vendor Matching
      </h1>

      {psOptions.length === 0 ? (
        <p className="text-center text-yellow-400">
          ⚠️ No problem statements submitted yet. Please submit one first.
        </p>
      ) : (
        <>
          {/* Form */}
          <div className="glass-card p-6 space-y-4 shadow-xl">
            <form onSubmit={handleSubmit} className="space-y-4">
              <div>
                <label className="block text-sm font-medium text-white/80 mb-1">
                  Select Problem Statement
                </label>
                <select
                  value={selectedPsId}
                  onChange={(e) => setSelectedPsId(e.target.value)}
                  className="w-full p-3 rounded-md bg-white/5 text-white border border-white/10 focus:outline-none focus:ring-2 focus:ring-blue-400"
                  required
                >
                  <option value="">Select a problem statement</option>
                  {psOptions.map((ps) => (
                    <option key={ps.id} value={ps.id}>
                      {ps.title} (ID: {ps.id})
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-sm font-medium text-white/80">
                  Number of vendors to shortlist ({topK})
                </label>
                <input
                  type="range"
                  min="5"
                  max="50"
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                  className="w-full mt-1"
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-white/80">
                  Batch size for LLM evaluation ({batchSize})
                </label>
                <input
                  type="range"
                  min="1"
                  max="10"
                  value={batchSize}
                  onChange={(e) => setBatchSize(Number(e.target.value))}
                  className="w-full mt-1"
                />
              </div>

              <button
                type="submit"
                disabled={loading || !selectedPsId}
                className={`w-full py-3 rounded-lg font-semibold text-white transition-all duration-300 ${
                  loading || !selectedPsId
                    ? 'bg-white/20 cursor-not-allowed'
                    : 'bg-blue-600 hover:bg-blue-700'
                }`}
              >
                {loading ? 'Matching...' : 'Match Vendors'}
              </button>
            </form>
            {error && <p className="text-red-400 text-center mt-2">{error}</p>}
          </div>

          {/* Results */}
          {results && (
            <div className="space-y-6">
              <h2 className="text-2xl font-bold text-white text-center">🎯 Results</h2>

              <div className="grid grid-cols-3 gap-4">
                <div className="glass-card p-4 text-center shadow">
                  <p className="text-white/80">Total Vendors Analyzed</p>
                  <p className="text-3xl font-bold text-white">{results.total_vendors_analyzed}</p>
                </div>
                <div className="glass-card p-4 text-center shadow">
                  <p className="text-white/80">Shortlisted Vendors</p>
                  <p className="text-3xl font-bold text-white">{results.shortlisted_vendors}</p>
                </div>
                <div className="glass-card p-4 text-center shadow">
                  <p className="text-white/80">Top Composite Score</p>
                  <p className={`text-3xl font-bold ${getScoreColor(results.top_composite_score)}`}>
                    {results.top_composite_score.toFixed(1)}%
                  </p>
                </div>
              </div>

              <div className="space-y-4">
                {results.results.map((result, index) => (
                  <div key={index} className="glass-card p-4 shadow rounded">
                    <div 
                      className="flex items-center justify-between cursor-pointer"
                      onClick={() => setExpandedVendor(expandedVendor === index ? null : index)}
                    >
                      <div className="flex items-center space-x-4 flex-1">
                        <input
                          type="checkbox"
                          checked={selectedVendors.includes(index)}
                          onChange={(e) => {
                            e.stopPropagation(); // Prevent triggering expand on checkbox click
                            toggleSelect(index);
                          }}
                          className="form-checkbox h-5 w-5 text-blue-600 bg-white/5 border-white/10 rounded"
                        />
                        <span className="text-white/60 font-bold text-lg">#{index + 1}</span>
                        <div className="flex-1">
                          <h3 className="font-semibold text-white text-lg">{result.name}</h3>
                          <p className={`text-2xl font-bold ${getScoreColor(result.composite_score)}`}>
                            {result.composite_score.toFixed(1)}%
                          </p>
                        </div>
                      </div>
                      <svg 
                        className={`w-6 h-6 text-white/60 transition-transform ${expandedVendor === index ? 'rotate-180' : ''}`}
                        fill="none" 
                        stroke="currentColor" 
                        viewBox="0 0 24 24"
                      >
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
                      </svg>
                    </div>

                    {expandedVendor === index && (
                      <div className="mt-4 space-y-4 pt-4 border-t border-white/10">
                        {/* Criteria Scores */}
                        <div className="grid md:grid-cols-2 gap-4">
                          {/* Domain Fit */}
                          <div>
                            <div className="flex justify-between mb-1">
                              <span className="text-white/80 font-medium">Domain Fit</span>
                              <span className={`font-semibold ${getScoreColor(result.domain_fit_score)}`}>
                                {result.domain_fit_score.toFixed(1)}%
                              </span>
                            </div>
                            <div className="w-full bg-white/10 rounded-full h-2.5">
                              <div
                                className={`h-2.5 rounded-full ${getProgressColor(result.domain_fit_score)}`}
                                style={{ width: `${result.domain_fit_score}%` }}
                              ></div>
                            </div>
                          </div>

                          {/* Tools Fit */}
                          <div>
                            <div className="flex justify-between mb-1">
                              <span className="text-white/80 font-medium">Tools/Tech Stack Fit</span>
                              <span className={`font-semibold ${getScoreColor(result.tools_fit_score)}`}>
                                {result.tools_fit_score.toFixed(1)}%
                              </span>
                            </div>
                            <div className="w-full bg-white/10 rounded-full h-2.5">
                              <div
                                className={`h-2.5 rounded-full ${getProgressColor(result.tools_fit_score)}`}
                                style={{ width: `${result.tools_fit_score}%` }}
                              ></div>
                            </div>
                          </div>

                          {/* Experience */}
                          <div>
                            <div className="flex justify-between mb-1">
                              <span className="text-white/80 font-medium">Experience/Track Record</span>
                              <span className={`font-semibold ${getScoreColor(result.experience_score)}`}>
                                {result.experience_score.toFixed(1)}%
                              </span>
                            </div>
                            <div className="w-full bg-white/10 rounded-full h-2.5">
                              <div
                                className={`h-2.5 rounded-full ${getProgressColor(result.experience_score)}`}
                                style={{ width: `${result.experience_score}%` }}
                              ></div>
                            </div>
                          </div>

                          {/* Scalability */}
                          <div>
                            <div className="flex justify-between mb-1">
                              <span className="text-white/80 font-medium">Scalability/Capacity</span>
                              <span className={`font-semibold ${getScoreColor(result.scalability_score)}`}>
                                {result.scalability_score.toFixed(1)}%
                              </span>
                            </div>
                            <div className="w-full bg-white/10 rounded-full h-2.5">
                              <div
                                className={`h-2.5 rounded-full ${getProgressColor(result.scalability_score)}`}
                                style={{ width: `${result.scalability_score}%` }}
                              ></div>
                            </div>
                          </div>
                        </div>

                        {/* Justification */}
                        <div>
                          <p className="font-medium text-white mb-2">📝 Justification</p>
                          <p className="text-white/80 text-sm">{result.justification}</p>
                        </div>

                        {/* Strengths */}
                        {result.strengths && result.strengths.length > 0 && (
                          <div>
                            <p className="font-medium text-green-400 mb-2">✅ Key Strengths</p>
                            <ul className="list-disc list-inside space-y-1">
                              {result.strengths.map((strength, i) => (
                                <li key={i} className="text-white/80 text-sm">{strength}</li>
                              ))}
                            </ul>
                          </div>
                        )}

                        {/* Concerns */}
                        {result.concerns && result.concerns.length > 0 && (
                          <div>
                            <p className="font-medium text-orange-400 mb-2">⚠️ Potential Concerns</p>
                            <ul className="list-disc list-inside space-y-1">
                              {result.concerns.map((concern, i) => (
                                <li key={i} className="text-white/80 text-sm">{concern}</li>
                              ))}
                            </ul>
                          </div>
                        )}

                        {/* Semantic Similarity (if available) */}
                        {result.similarity_percentage && (
                          <div>
                            <div className="flex justify-between mb-1">
                              <span className="text-white/60 text-sm">Semantic Similarity</span>
                              <span className="text-white/60 text-sm">{result.similarity_percentage.toFixed(1)}%</span>
                            </div>
                            <div className="w-full bg-white/5 rounded-full h-1.5">
                              <div
                                className="bg-blue-400 h-1.5 rounded-full"
                                style={{ width: `${result.similarity_percentage}%` }}
                              ></div>
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                ))}
              </div>

              {/* Comparison Table */}
              {selectedVendors.length > 1 && (
                <div className="space-y-4 mt-8">
                  <h2 className="text-2xl font-bold text-white text-center">📊 Vendor Comparison</h2>
                  <div className="glass-card p-4 shadow rounded overflow-x-auto">
                    <table className="min-w-full divide-y divide-white/10">
                      <thead>
                        <tr>
                          <th className="px-6 py-3 text-left text-sm font-medium text-white/80">Vendor</th>
                          <th className="px-6 py-3 text-left text-sm font-medium text-white/80">Composite Score</th>
                          <th className="px-6 py-3 text-left text-sm font-medium text-white/80">Domain Fit</th>
                          <th className="px-6 py-3 text-left text-sm font-medium text-white/80">Tools/Tech Stack Fit</th>
                          <th className="px-6 py-3 text-left text-sm font-medium text-white/80">Experience/Track Record</th>
                          <th className="px-6 py-3 text-left text-sm font-medium text-white/80">Scalability/Capacity</th>
                          <th className="px-6 py-3 text-left text-sm font-medium text-white/80">Semantic Similarity</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/10">
                        {selectedVendors.map((index) => {
                          const result = results.results[index];
                          return (
                            <tr key={index}>
                              <td className="px-6 py-4 whitespace-nowrap text-sm font-medium text-white">
                                {result.name} (#{index + 1})
                              </td>
                              <td className={`px-6 py-4 whitespace-nowrap text-sm ${getScoreColor(result.composite_score)}`}>
                                {result.composite_score.toFixed(1)}%
                              </td>
                              <td className={`px-6 py-4 whitespace-nowrap text-sm ${getScoreColor(result.domain_fit_score)}`}>
                                {result.domain_fit_score.toFixed(1)}%
                              </td>
                              <td className={`px-6 py-4 whitespace-nowrap text-sm ${getScoreColor(result.tools_fit_score)}`}>
                                {result.tools_fit_score.toFixed(1)}%
                              </td>
                              <td className={`px-6 py-4 whitespace-nowrap text-sm ${getScoreColor(result.experience_score)}`}>
                                {result.experience_score.toFixed(1)}%
                              </td>
                              <td className={`px-6 py-4 whitespace-nowrap text-sm ${getScoreColor(result.scalability_score)}`}>
                                {result.scalability_score.toFixed(1)}%
                              </td>
                              <td className="px-6 py-4 whitespace-nowrap text-sm text-white/80">
                                {result.similarity_percentage ? `${result.similarity_percentage.toFixed(1)}%` : 'N/A'}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <div className="text-center mt-6">
                <button
                  onClick={handleDownload}
                  className="bg-green-600 hover:bg-green-700 text-white py-2 px-6 rounded-lg font-semibold transition-all duration-300"
                >
                  📤 Download Results as JSON
                </button>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};

export default VendorMatching;