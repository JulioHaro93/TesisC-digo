import React, { useState } from "react";
import axios from "axios";
import {useParams, useNavigate} from 'react-router-dom';
import { uploadImage } from "../services/images";
const vegetations = [
  "Bosque perenifolio","Bosque mesófilo","Selva baja caducifolia","Selva alta perennifolia",
  "Selva mediana perennifolia","Matorral xerófilo","Pastizal","Manglar","Humedal",
  "Sabana","Pantano","Vegetación de ribera","Vegetación perturbada"
];

const seasons = ["Primavera", "Verano", "Otoño", "Invierno"];

export default function ImageUploader() {
    const userId = localStorage.getItem("userId");
    const token = localStorage.getItem("authToken");
    const [file, setFile] = useState(null);
    const [metadata, setMetadata] = useState({
      description: "",
      family: "",
      order: "",
      bmwp: "",
      vegetation: "",
      season: "",
    });
  const [loading, setLoading] = useState(false);
  const [predicted, setPredicted] = useState(null);

  const handleUpload = async () => {
    if (!file) return alert("Selecciona una imagen primero.");
    setLoading(true);
    const nameFile = file.name;
    console.log("Nombre del archivo:", nameFile);
    try {
      const formData = new FormData();
      formData.append("file", file);

      const uploadResData = await axios.post(`http://localhost:8080/api/images/uploadImage`, formData, {
        headers: { "Content-Type": "multipart/form-data",
            "Authorization": `Bearer ${token}`,
         },
      });
      console.log("Respuesta de la subida:", uploadResData.data.image);
      const idImage = uploadResData.data.image._id || uploadResData.data.image._id;
      console.log("Imagen subida:", idImage);

      const flaskForm = new FormData();
      flaskForm.append("file", file);

      const predictRes = await axios.post("http://localhost:9090/predict", flaskForm, {
        headers: { "Content-Type": "multipart/form-data" },
        responseType: 'blob'
      });
      
       const blob = new Blob([response.data], { type: response.headers['content-type'] });
      const url = window.URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.setAttribute
      console.log("Respuesta del clasificador:", predictRes.data);
      
      const { family, order, bmwp, probability } = predictRes.data;
      setPredicted({ family, order, bmwp, probability });
      setMetadata((prev) => ({
        ...prev,
        family,
        order,
        bmwp,
      }));
      console.log("Metadatos actualizados:");
      console.log(idImage, metadata);
      const imageData = await axios.post(`http://localhost:8080/api/imageData/createImageData/${idImage}`, metadata, {
        headers: { Authorization: `Bearer ${token}` },
      });
      const uploadRes = await uploadImage(userId, file, imageData);
      alert("Imagen y metadatos guardados correctamente");
    } catch (err) {
      console.error(err);
      alert("Error al procesar la imagen");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="p-4 bg-gray-800 text-white rounded-xl max-w-lg mx-auto">
      <h2 className="text-xl font-bold mb-2">Clasificador de Macroinvertebrados</h2>
      
      <input
        type="file"
        onChange={(e) => setFile(e.target.files[0])}
        className="mb-3"
      />

      {file && <img src={URL.createObjectURL(file)} alt="preview" className="w-64 mb-3 rounded" />}

      <input
        type="text"
        placeholder="Descripción"
        value={metadata.description}
        onChange={(e) => setMetadata({ ...metadata, description: e.target.value })}
        className="block w-full mb-2 p-2 rounded text-black"
      />

      <select
        value={metadata.vegetation}
        onChange={(e) => setMetadata({ ...metadata, vegetation: e.target.value })}
        className="block w-full mb-2 p-2 text-black"
      >
        <option value="">Selecciona vegetación</option>
        {vegetations.map((v) => <option key={v} value={v}>{v}</option>)}
      </select>

      <select
        value={metadata.season}
        onChange={(e) => setMetadata({ ...metadata, season: e.target.value })}
        className="block w-full mb-2 p-2 text-black"
      >
        <option value="">Selecciona temporada</option>
        {seasons.map((s) => <option key={s} value={s}>{s}</option>)}
      </select>

      {predicted && (
        <div className="p-2 bg-gray-700 rounded mb-2">
          <p><b>Familia:</b> {predicted.family}</p>
          <p><b>Orden:</b> {predicted.order}</p>
          <p><b>BMWP:</b> {predicted.bmwp}</p>
          <p><b>Confianza:</b> {(predicted.probability * 100).toFixed(2)}%</p>
        </div>
      )}

      <button
        onClick={handleUpload}
        disabled={loading}
        className="bg-green-600 hover:bg-green-700 p-2 rounded w-full"
      >
        {loading ? "Procesando..." : "Subir y Clasificar"}
      </button>
    </div>
  );
}
