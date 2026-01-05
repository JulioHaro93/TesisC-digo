import React, { useState, useEffect } from "react";
import { useParams, useNavigate } from "react-router-dom";
import axios from "axios";
import { getImages } from "../services/images";
import ImageCard from "./ImageCard";
import ImageCarousel from "./ImageCarousel";
import UploadForm from "./UploadForm";
import ImageDataForm from "./ImageDataForm";
import { getToken, getUserFromStorage } from "../utils/auth";
import "../styles/ImageCard.css";

export default function Profile() {
  const { id } = useParams();
  const [user, setUser] = useState(null);
  const [images, setImages] = useState([]);
  const [carouselIndex, setCarouselIndex] = useState(null);
  const [loading, setLoading] = useState(true);
  const [selectedImageData, setSelectedImageData] = useState(null);

  const token = getToken();
  const currentUser = getUserFromStorage();
  const navigate = useNavigate();


  const canUpload = currentUser?._id === id;
  const canModifyUser =
    currentUser && (currentUser.roles === "superAdminRole" || currentUser._id === id);
  const canDeleteUser = canModifyUser;
  const canActivateUser = currentUser?.roles === "superAdminRole";

  useEffect(() => {
    const fetchData = async () => {
      try {
        const userRes = await axios.get(`http://localhost:8080/api/profile/${id}`, {
          headers: { Authorization: `Bearer ${token}` },
        });
        setUser(userRes.data);
        
        const imgs = await getImages(userRes.data.images, id, 0, 10);

        setImages(imgs || []);
      } catch (err) {
        console.error(err);
        setUser(null);
        setImages([]);
      } finally {
        setLoading(false);
      }
    };
    fetchData();
  }, [id]);

  const openCarousel = async (image) => {
    setCarouselIndex(images.findIndex((img) => img._id === image._id));
    
    try {
      const res = await axios.get(`http://localhost:8080/api/imageData/${image._id}`, {
        headers: { Authorization: `Bearer ${token}` },
      });

      setSelectedImageData(res.data.imagenes.imageData);
    } catch {
      setSelectedImageData(null);
    }
  };

  const closeCarousel = () => {
    setCarouselIndex(null);
    setSelectedImageData(null);
  };

  const handleUpdateImage = (imageId, action, metadata) => {
    if (action === "delete") setImages((prev) => prev.filter((img) => img._id !== imageId));
    if (action === "update")
      setImages((prev) =>
        prev.map((img) => (img._id === imageId ? { ...img, metadata } : img))
      );
  };

  const handleUpload = (newImage) => setImages((prev) => [newImage, ...prev]);

  const handleModifyUser = async (updatedData) => {
    try {
      const res = await axios.put(`http://localhost:8080/api/users/${id}`, updatedData, {
        headers: { Authorization: `Bearer ${token}` },
      });
      setUser(res.data);
      alert("Usuario modificado correctamente");
    } catch (err) {
      console.error(err);
      alert("Error al modificar usuario");
    }
  };

  const handleToggleActive = async () => {
    if (!user) return;
    try {
      const res = await axios.put(`http://localhost:8080/api/unactiveUser/${id}`,
        { validate: !user.activo },
        { headers: { Authorization: `Bearer ${token}` } }
      );
      setUser(res.data);
      alert(`Usuario ${res.data.active ? "activado" : "inactivado"} correctamente`);
    } catch (err) {
      console.error(err);
      alert("Error al cambiar el estado del usuario");
    }
  };

  // Eliminar usuario
  const handleDeleteUser = async () => {
    if (!window.confirm("¿Deseas eliminar este usuario?")) return;
    try {
      await axios.delete(`http://localhost:8080/api/users/${id}`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      alert("Usuario eliminado correctamente");
      navigate("/dashboard");
    } catch (err) {
      console.error(err);
      alert("Error al eliminar usuario");
    }
  };

  const handleGoDashboard = () => navigate("/dashboard");

  return (
    <div className="profile-container">
      {loading ? (
        <p>Cargando...</p>
      ) : (
        <>
          {user && (
            <div className="user-info">
              <h2 style={{ color: "white" }}>{user.nombre}</h2>
              <p style={{color: "wheat"}}>Email: {user.correo}</p>
              <p style={{color: "wheat"}}>Rol: {user.roles}</p>
              <p style={{color: "wheat"}}>Institución: {user.institution}</p>
              <p style={{color: "wheat"}}>Perfil: {user.skill}</p>
              <p style={{color: "wheat"}}>Activo: {user.activo ? "Sí" : "No"}</p>
            </div>
          )}

          <button onClick={handleGoDashboard} style={{ marginTop: "10px",  color:"whitesmoke"}}>
            Volver al Dashboard
          </button>

          {images.length === 0 ? (
            <p>El usuario no ha subido imágenes aún</p>
          ) : (
            <div className="image-grid">
              {images.map((img) => (
                <ImageCard key={img._id} image={img} onClick={() => openCarousel(img)} />
              ))}
            </div>
          )}

          {/* Subir imagen solo si es su propio perfil */}
          {canUpload && (
            <div style={{ marginTop: "20px" }}>
              <UploadForm userId={id} onUpload={handleUpload} />
            </div>
          )}

          {/* Botones para modificar / eliminar usuario */}
          {canModifyUser && (
            <div style={{ marginTop: "20px" }}>
              <button
                style={{ marginRight: "10px", backgroundColor: "blue", color: "white" }}
                onClick={() => handleModifyUser({ nombre: "Nuevo Nombre" })}
              >
                Modificar usuario
              </button>

              {canDeleteUser && (
                <button
                  style={{ backgroundColor: "red", color: "white", marginRight: "10px" }}
                  onClick={handleDeleteUser}
                >
                  Eliminar usuario
                </button>
              )}
            </div>
          )}

          {/* Botón activar/inactivar solo superAdmin */}
          {canActivateUser && (
            <div style={{ marginTop: "10px" }}>
              <button
                style={{
                  backgroundColor: user?.active ? "orange" : "green",
                  color: "white",
                }}
                onClick={handleToggleActive}
              >
                {user?.active ? "Inactivar usuario" : "Activar usuario"}
              </button>
            </div>
          )}

          {/* Carrusel y edición de imágenes */}
          {carouselIndex !== null && (
            <>
              <ImageCarousel
                images={images}
                initialIndex={carouselIndex}
                onClose={closeCarousel}
                onUpdate={handleUpdateImage}
              />
              <ImageDataForm
                imageId={images[carouselIndex]._id}
                existingData={selectedImageData}
                onClose={closeCarousel}
              />
            </>
          )}
        </>
      )}
    </div>
  );
}
