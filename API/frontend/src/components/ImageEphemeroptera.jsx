import React, { useState } from 'react';
import '../styles/Ephemeroptera.css';
import familiesData from '../lib/familiesDos.json';
import vegetationsData from '../lib/vegetations.json';
import seasonsData from '../lib/seasons.json';
import axios from 'axios';

export default function ImageEphemeroptera() {
  const [image, setImage] = useState(null);
  const [predictedFamily, setPredictedFamily] = useState('');
  const [order, setOrder] = useState('');
  const [bmwp, setBmwp] = useState(null);
  const [vegetation, setVegetation] = useState('');
  const [season, setSeason] = useState('');
  const [loading, setLoading] = useState(false);

  const handleUpload = async () => {
    if (!image) return alert("Selecciona una imagen primero");

    const formData = new FormData();
    formData.append('image', image);
    setLoading(true);

    try {
      // Llamada al clasificador
      const res = await axios.post('http://localhost:9090/predict', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });

      console.log('Respuesta del clasificador:', res.data);

      if (res.data && res.data.prediction) {
        const predicted = res.data.prediction;
        setPredictedFamily(predicted);

        // Buscar orden y bmwp en familiesData
        let foundOrder = '';
        let foundBmwp = null;
        for (const [ord, families] of Object.entries(familiesData)) {
          const match = families.find(f => f.family === predicted);
          if (match) {
            foundOrder = ord;
            foundBmwp = match.bmwp;
            break;
          }
        }
        setOrder(foundOrder);
        setBmwp(foundBmwp);

        // Guardar en backend si es necesario
        await axios.post('http://localhost:8080/api/saveImageEphemeroptera', {
          family: predicted,
          order: foundOrder,
          bmwp: foundBmwp,
          vegetation,
          season,
        });

        alert('Imagen procesada y guardada correctamente');
      } else {
        alert('Error: el clasificador no devolvió predicción');
      }

    } catch (err) {
      console.error(err);
      alert('Error al procesar la imagen');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="p-4 bg-gray-900 text-white rounded-2xl w-full max-w-3xl mx-auto shadow-lg">
      <h2 className="text-2xl font-semibold mb-4">Clasificación de Macroinvertebrado</h2>

      <input
        type="file"
        accept="image/*"
        onChange={(e) => setImage(e.target.files[0])}
        className="mb-4"
      />

      <button
        onClick={handleUpload}
        disabled={loading}
        className="bg-green-600 hover:bg-green-700 px-4 py-2 rounded-lg"
      >
        {loading ? "Procesando..." : "Subir imagen"}
      </button>

      {predictedFamily && (
        <div className="mt-6 space-y-3">
          <p><strong>Familia detectada:</strong> {predictedFamily}</p>
          <p><strong>Orden:</strong> {order}</p>
          <p><strong>BMWP:</strong> {bmwp}</p>

          <div className="mt-4">
            <label className="block mb-1">Vegetación:</label>
            <select
              value={vegetation}
              onChange={(e) => setVegetation(e.target.value)}
              className="text-black rounded-lg p-1"
            >
              <option value="">Seleccionar...</option>
              {vegetationsData.vegetations.map((v) => (
                <option key={v} value={v}>{v}</option>
              ))}
            </select>
          </div>

          <div className="mt-4">
            <label className="block mb-1">Temporada:</label>
            <select
              value={season}
              onChange={(e) => setSeason(e.target.value)}
              className="text-black rounded-lg p-1"
            >
              <option value="">Seleccionar...</option>
              {seasonsData.seasons.map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
          </div>
        </div>
      )}
    </div>
  );
}

