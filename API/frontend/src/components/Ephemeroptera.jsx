import React from "react";
import '../styles/Ephemeroptera.css';
import { useNavigate } from "react-router-dom";
import UploadEphemeroptera from "./UploadEphemeroptera.jsx";
import EphemeropteraImg from "../imgs/Ephemeroptera.png";

export default function Ephemeroptera() {
  const navigate = useNavigate();

  const handleClick = () => {
    navigate('/dashboard');
  };

  return (
    <div>
      <h1>Evaluar Ephemeroptera</h1>
      <div className="content-ephemeroptera">
        <br />
        <p>
          Para evaluar una imagen de Ephemeroptera tomar en consideración que actualmente sólo podemos
          evaluar imágenes de ninfas de Ephemeroptera de sólo 5 familias: Baetidae, Caenidae,
          Ephemeridae, Heptageniidae y Leptophlebiidae.
        </p>
        <br>
        </br>
        <img src={EphemeropteraImg} alt="Ejemplo Ephemeroptera" />
        <UploadEphemeroptera />
      </div>
      <button onClick={handleClick}>Volver al dashboard</button>
    </div>
  );
}
