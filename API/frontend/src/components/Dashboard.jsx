import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { useNavigate } from 'react-router-dom';
import { getToken, clearUser } from '../utils/auth';
import UserCard from './UserCard';
import '../styles/Dashboard.css';

export default function Dashboard() {
  const [users, setUsers] = useState([]);
  const [loading, setLoading] = useState(true);
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [filter, setFilter] = useState('all');
  const [search, setSearch] = useState('');
  const navigate = useNavigate();
  const token = getToken();
  const limit = 10;

  useEffect(() => {
    if (!token) {
      navigate('/');
      return;
    }
    fetchUsers(page);
  }, [page, token, navigate]);

  const fetchUsers = async (page) => {
    setLoading(true);
    try {
      const skip = (page - 1) * limit;
      const res = await axios.get(
        `http://localhost:8080/api/SeeUsers?skip=${skip}&limit=${limit}`,
        { headers: { Authorization: `Bearer ${token}` } }
      );

      const data = res.data.result;
      setUsers(data.users || []);
      setTotalPages(data.totalPages || 1);
    } catch (err) {
      console.error(err);
      alert('Error al cargar usuarios');
    } finally {
      setLoading(false);
    }
  };

  const handleLogout = () => {
    clearUser();
    navigate('/');
  };

  const handleSearch = (e) => {
    setSearch(e.target.value.toLowerCase());
  };

  const filteredUsers = users.filter((user) => {
    const term = search.trim();
    if (!term) return true;
    return (
      user.nombre?.toLowerCase().includes(term) ||
      user.correo?.toLowerCase().includes(term) ||
      user.nickname?.toLowerCase().includes(term) ||
      user.roles?.toLowerCase().includes(term)
    );
  });

  const renderUsers = () => {
    if (loading) return <p className="loading">Cargando usuarios...</p>;
    if (filteredUsers.length === 0)
      return <p className="error">No se encontraron usuarios</p>;

    return (
      <div className="users-grid">
        {filteredUsers.map((user) => (
          <UserCard key={user._id} user={user} />
        ))}
      </div>
    );
  };

  return (
    <div className="dashboard-container">
      <header className="dashboard-header">
        <div className="header-left">
          <h1>Usuarios de Ephemeroptera</h1>
          <p>Sistema pensado para la preducción de clases de Ephemeropteros</p>
        </div>
        <div className="header-right">
          <input
            type="text"
            placeholder="Buscar usuarios..."
            value={search}
            onChange={handleSearch}
          />
          <button onClick={handleLogout}>Cerrar Sesión</button>
        </div>
      </header>

      <div className="dashboard-grid">
        <aside className="sidebar">
          <h3>Navegación</h3>
          <button onClick={() => navigate('/Dashboard')} className="nav-item active">
            Usuarios
          </button>
          <button onClick={() => navigate('/Ephemeroptera')} className="nav-item">
            Evaluar Ephemerópteros
          </button>
          <button onClick={() => navigate('/Images')} className="nav-item">
            Imágenes
          </button>
          <button onClick={() => navigate('/Config')} className="nav-item">
            Configuración
          </button>
        </aside>

        <main className="main-content">
          {renderUsers()}
          <div className="pagination">
            <button
              onClick={() => setPage((prev) => Math.max(prev - 1, 1))}
              disabled={page <= 1}
            >
              Anterior
            </button>
            <span>Página {page} de {totalPages}</span>
            <button
              onClick={() => setPage((prev) => prev + 1)}
              disabled={page >= totalPages}
            >
              Siguiente
            </button>
          </div>
        </main>
      </div>
    </div>
  );
}
